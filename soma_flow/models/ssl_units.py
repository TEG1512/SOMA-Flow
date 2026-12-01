"""HuBERT 의미 단위(보조 정답) 만들기. 꺼져도 다시 실행하면 끝난 조각은 건너뛴다.

학습 데이터 npz 에는 멜·f0 만 있고 파형이 없다 → 정답 멜을 NVIDIA 원본 BigVGAN 으로 소리 내고(사람 녹음과
거의 같은 소리), 16kHz 로 바꿔 chinese-hubert-base(GPT-SoVITS 가 쓰는 것과 같은 SSL) 9층 특징을 뽑는다.
9층: HuBERT 논문·후속 연구에서 음소 정보가 가장 진하고 화자 정보는 옅은 층. 단위는 k-means 1024.
HuBERT 50Hz(20ms) → 멜 프레임(11.6ms)에 가장 가까운 단위를 붙인다. 단위는 uint16 이라 수백 시간도 수백 MB.

사용
  python -m soma_flow.models.ssl_units fit     [--dev cuda:0] [--clips 3000]          # k-means 중심 1024개
  python -m soma_flow.models.ssl_units extract [--dev cuda:0] [--shard 0/1]          # 모든 원천 → 조각 파일
  python -m soma_flow.models.ssl_units merge                                          # 조각 → units.npy + index.json
  python -m soma_flow.models.ssl_units check                                          # 덮은 비율·단위 분포"""
import argparse
import os
from soma_flow.paths import workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import os

HUBERT = os.path.join(SOMA_EXT_ROOT, r"GPT-SoVITS-v2pro-20250604-nvidia50\GPT_SoVITS\pretrained_models\chinese-hubert-base")
OUT = os.path.join(SOMA_DATA_ROOT, r"v7_units")
LAYER, K = 9, 1024
SR, HOP = 44100, 512
PAD_DB = float(np.log(1e-5))
CENT = os.path.join(OUT, "centroids.npy")
UNITS, INDEX = os.path.join(OUT, "units.npy"), os.path.join(OUT, "index.json")
STATES, CALIB = os.path.join(OUT, "states.npy"), os.path.join(OUT, "states_calib.json")
QUAL = os.path.join(OUT, "quality.json")                 # path → UTMOS (클립 음질)


def calibrate(S, out=None):
    """눈금: AST 확률은 말소리 위에서 낮게 나온다 → 채널마다 0 기준(lo)과 1 기준(hi)을 데이터에서 정한다."""
    from soma_flow.models.voice_states import CH
    cal = {}
    n = len(S)
    sub = S[np.random.default_rng(0).integers(0, n, min(n, 5_000_000))].astype(np.float32) / 255 if n else np.zeros((1, len(CH)), np.float32)
    for c, name in enumerate(CH):
        x = sub[:, c]
        if name == "tremble":
            lo, hi = 0.0, 1.0
        else:
            lo = float(max(0.05, np.percentile(x, 97)))
            hi = float(max(lo + 0.1, np.percentile(x, 99.5)))
        cal[name] = dict(lo=round(lo, 4), hi=round(hi, 4), frac_on=round(float((x > lo).mean()), 5))
    json.dump(cal, open(out or CALIB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("상태 눈금:", cal, flush=True)
    return cal
BLOCK = 2048


def sources():
    """학습에 쓰는 모든 원천의 manifest → [(이름, 경로)]"""
    from soma_flow.data.audio_spec import COLLOQ_DIR as KS, MULTI_DIR as V5
    from soma_flow.training.legacy_train_v2 import ROOT
    V6 = os.path.join(SOMA_DATA_ROOT, r"v6_mel")
    out = [("studio", os.path.join(ROOT, "manifest.jsonl")), ("kspon", os.path.join(KS, "manifest.jsonl")),
           ("v5", os.path.join(V5, "manifest.jsonl")), ("v6", os.path.join(V6, "manifest.jsonl"))]
    for n in ("aug", "aug_low", "stream", "soma_self"):
        out.append((n, os.path.join(V6, n, "manifest.jsonl")))
    return [(n, p) for n, p in out if os.path.exists(p)]


def all_rows():
    seen, rows = set(), []
    for n, mp in sources():
        for l in open(mp, encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            p = r.get("path")
            if not p or p in seen or r.get("src") == "distill":
                continue
            seen.add(p)
            rows.append(dict(path=p, nf=int(r.get("nf") or 0), src=n, text=r.get("text") or "", emo=r.get("emo")))
    rows.sort(key=lambda r: r["path"])
    return rows


class Ears:
    """멜 → (BigVGAN) → 16kHz → HuBERT 9층 특징"""

    def __init__(self, dev, states=False):
        from soma_flow.models.vocoder import BV_DIR, NAME
        sys.path.insert(0, BV_DIR)
        import bigvgan
        from transformers import HubertModel
        self.dev = torch.device(dev)
        self.bf16 = torch.cuda.get_device_capability(self.dev)[0] >= 8
        G = bigvgan.BigVGAN.from_pretrained(NAME, use_cuda_kernel=False)
        G.remove_weight_norm()
        self.G = G.eval().to(self.dev)
        self.H = HubertModel.from_pretrained(HUBERT).eval().to(self.dev)
        import torchaudio
        self.rs = torchaudio.transforms.Resample(SR, 16000).to(self.dev)
        self.ast = None
        if states:                                   # 목소리 상태(웃음·울먹임·속삭임 …) 판별기
            from transformers import ASTFeatureExtractor, ASTForAudioClassification
            from soma_flow.models.voice_states import AST_NAME
            self.fx = ASTFeatureExtractor.from_pretrained(AST_NAME)
            self.ast = ASTForAudioClassification.from_pretrained(AST_NAME).eval().to(self.dev)
        self.last_w16 = None
        self.mos = None
        if states:                                   # 음질 점수(UTMOS) — v7 음질 입구의 정답
            self.mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(self.dev).eval()

    @torch.inference_mode()
    def feats(self, mels):
        """mels: [np (T,128) float] → [torch (T50,768) float16 (cpu)]"""
        T = max(len(m) for m in mels)
        x = torch.full((len(mels), 128, T), PAD_DB)
        for i, m in enumerate(mels):
            x[i, :, :len(m)] = torch.from_numpy(np.asarray(m, np.float32).T)
        x = x.to(self.dev)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.bf16):
            w = self.G(x)[:, 0].float()
        w = self.rs(w)
        out = []
        n16 = [int(len(m) * HOP / SR * 16000) for m in mels]
        wn = torch.zeros_like(w)
        for i, n in enumerate(n16):              # do_normalize: 발화마다 평균 0 · 분산 1 (유효 구간만)
            s = w[i, :n]
            wn[i, :n] = (s - s.mean()) / (s.std() + 1e-7)
        with torch.autocast("cuda", torch.float16, enabled=True):
            hs = self.H(wn, output_hidden_states=True).hidden_states[LAYER].float()
        for i, n in enumerate(n16):
            out.append(hs[i, :max(1, n // 320)].half().cpu())
        self.last_w16 = [w[i, :n].float().cpu().numpy() for i, n in enumerate(n16)]
        return out

    @torch.inference_mode()
    def _ast(self, waves, bs=16):
        P = []
        for s in range(0, len(waves), bs):
            iv = self.fx(waves[s:s + bs], sampling_rate=16000, return_tensors="pt")["input_values"].to(self.dev)
            with torch.autocast("cuda", torch.float16, enabled=True):
                P.append(torch.sigmoid(self.ast(input_values=iv).logits.float()).cpu().numpy())
        return np.concatenate(P) if P else np.zeros((0, 527), np.float32)

    @torch.inference_mode()
    def quality(self):
        """바로 앞 feats() 의 소리마다 UTMOS(1~5)"""
        out = []
        for w in self.last_w16:
            x = torch.from_numpy(np.asarray(w, np.float32))[None].to(self.dev)
            out.append(float(self.mos(x, 16000)) if x.shape[1] >= 1600 else 0.0)
        return out

    def states(self, f0s, nfs, flag=0.1, win=2.0, hop=0.5):
        """바로 앞 feats() 의 소리로 클립마다 (nf, C) uint8 상태. AST: 클립 전체 → 걸린 클립만 2초 창으로 위치 찾기."""
        from soma_flow.models.voice_states import AUDIOSET, C, tremble
        ws = self.last_w16
        clip = self._ast(ws)
        out = []
        for i, (w, nf) in enumerate(zip(ws, nfs)):
            S = np.zeros((nf, C), np.float32)
            hit = any(clip[i, ids].max() > flag for ids in AUDIOSET.values())
            if hit:
                L, H = int(win * 16000), int(hop * 16000)
                starts = list(range(0, max(1, len(w) - L + 1), H)) or [0]
                if starts[-1] + L < len(w):
                    starts.append(max(0, len(w) - L))
                pw = self._ast([w[a:a + L] for a in starts])
                acc = np.zeros((nf, C), np.float32); cnt = np.zeros((nf, 1), np.float32)
                for a, pr in zip(starts, pw):
                    f0_, f1_ = int(a / 16000 * SR / HOP), min(nf, int((a + L) / 16000 * SR / HOP) + 1)
                    for c, ids in AUDIOSET.items():
                        acc[f0_:f1_, c] += pr[ids].max()
                    cnt[f0_:f1_] += 1
                S = acc / np.maximum(cnt, 1)
            if f0s[i] is not None:
                S[:, 6] = tremble(f0s[i][:nf])[:nf] if len(f0s[i]) >= nf else np.pad(tremble(f0s[i]), (0, nf - len(f0s[i])))
            out.append(np.clip(np.round(S * 255), 0, 255).astype(np.uint8))
        return out


def to_mel_rate(u50, nf):
    """50Hz 단위 → 멜 프레임 nf 개(프레임 가운데 시각에 가장 가까운 것)"""
    t = (np.arange(nf) + 0.5) * HOP / SR * 50
    j = np.clip(np.floor(t).astype(np.int64), 0, len(u50) - 1)
    return u50[j]


def batches_of(rows, max_frames):
    rows = sorted(rows, key=lambda r: r["nf"])
    out, cur, mx = [], [], 0
    for r in rows:
        mx2 = max(mx, r["nf"])
        if cur and mx2 * (len(cur) + 1) > max_frames:
            out.append(cur); cur, mx2 = [], r["nf"]
        cur.append(r); mx = mx2
    if cur:
        out.append(cur)
    return out


def load_mel(p):
    try:
        return np.load(p)["mel"].astype(np.float32)
    except Exception:
        return None


def load_mf(p):
    try:
        d = np.load(p)
        return d["mel"].astype(np.float32), (d["f0"].astype(np.float32) if "f0" in d.files else None)
    except Exception:
        return None, None


def kmeans(X, k, iters=40, seed=0):
    """GPU k-means (k-means++ 비슷한 시작: 무작위 표본 → 먼 점 위주로). X: (N,768) float16 cuda"""
    g = torch.Generator(device=X.device).manual_seed(seed)
    N = X.shape[0]
    Xf = X.float()
    C = Xf[torch.randint(0, N, (1,), device=X.device, generator=g)]
    sub = Xf[torch.randperm(N, device=X.device, generator=g)[:min(N, 200000)]]
    d2 = ((sub - C) ** 2).sum(1)
    for _ in range(1, k):                        # k-means++ (부분 표본에서)
        p = d2 / d2.sum()
        c = sub[torch.multinomial(p, 1, generator=g)]
        C = torch.cat([C, c], 0)
        d2 = torch.minimum(d2, ((sub - c) ** 2).sum(1))
    for it in range(iters):
        acc = torch.zeros_like(C); cnt = torch.zeros(k, device=X.device)
        tot = 0.
        for s in range(0, N, 65536):
            xb = Xf[s:s + 65536]
            dd = (xb ** 2).sum(1, keepdim=True) - 2 * xb @ C.T + (C ** 2).sum(1)[None]
            a = dd.argmin(1)
            tot += float(dd.gather(1, a[:, None]).sum())
            acc.index_add_(0, a, xb); cnt.index_add_(0, a, torch.ones_like(a, dtype=torch.float))
        empty = cnt == 0
        C = torch.where(empty[:, None], Xf[torch.randint(0, N, (k,), device=X.device, generator=g)], acc / cnt.clamp(min=1)[:, None])
        print(f"  k-means {it + 1}/{iters} · 평균 거리 {tot / N:.3f} · 빈 중심 {int(empty.sum())}", flush=True)
    return C


def assign(Hf, C):
    xb = Hf.float()
    return ((xb ** 2).sum(1, keepdim=True) - 2 * xb @ C.T + (C ** 2).sum(1)[None]).argmin(1)


def cmd_fit(a):
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(CENT) and not a.force:
        print(f"이미 있음: {CENT} (다시 하려면 --force)", flush=True); return
    rows = [r for r in all_rows() if 40 < r["nf"] < 1000]
    rnd = random.Random(7)
    by = {}
    for r in rows:
        by.setdefault(r["src"], []).append(r)
    pick = []
    per = max(1, a.clips // max(1, len(by)))
    for n, rr in by.items():                     # 원천마다 고르게(스튜디오만 잔뜩 뽑히지 않게)
        rnd.shuffle(rr); pick += rr[:per]
    print(f"k-means 표본 클립 {len(pick)}개 (원천 {len(by)}개)", flush=True)
    E = Ears(a.dev)
    feats = []
    t0 = time.time()
    for i, b in enumerate(batches_of(pick, a.frames)):
        ms = [load_mel(r["path"]) for r in b]
        ms = [m for m in ms if m is not None and len(m) > 8]
        if ms:
            feats += E.feats(ms)
        if i % 20 == 0:
            print(f"  특징 {sum(len(f) for f in feats)}프레임 · {time.time() - t0:.0f}초", flush=True)
    X = torch.cat(feats, 0)
    if X.shape[0] > a.max_frames:
        X = X[torch.randperm(X.shape[0])[:a.max_frames]]
    del E; torch.cuda.empty_cache()
    C = kmeans(X.to(a.dev), K)
    np.save(CENT, C.cpu().numpy().astype(np.float32))
    print(f"완료: {CENT} · 표본 {X.shape[0]}프레임", flush=True)


def _part(bi):
    return os.path.join(OUT, f"part_{bi:05d}.npz")


def _claim(bi):
    """조각 bi 를 이 프로세스가 맡는다(잠금 파일). 맡은 프로세스가 죽었으면 잠금을 빼앗는다. 맡았으면 True."""
    import psutil
    lk = os.path.join(OUT, f"part_{bi:05d}.lock")
    for _ in range(2):
        if os.path.exists(_part(bi)):
            return False
        try:
            fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode()); os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(open(lk).read().strip() or 0)
            except Exception:
                pid = 0
            if pid == os.getpid():
                return True
            if pid and psutil.pid_exists(pid):
                return False
            try:
                os.remove(lk)                          # 주인 없는 잠금
            except OSError:
                return False
    return False


def _release(bi):
    try:
        os.remove(os.path.join(OUT, f"part_{bi:05d}.lock"))
    except OSError:
        pass


def cmd_extract(a):
    """--shard auto: 두 GPU(또는 여러 창)가 조각을 하나씩 '맡아' 나눠 한다(잠금 파일). --wait: 남이 맡은 조각까지 끝날 때까지 기다림.
    --shard i/n: 예전 방식(정해진 몫만)."""
    if not os.path.exists(CENT):
        sys.exit("먼저 fit 을 실행하세요")
    rows = all_rows()
    blocks = [rows[s:s + BLOCK] for s in range(0, len(rows), BLOCK)]
    auto = a.shard == "auto"
    if auto:
        mine = list(range(len(blocks)))
        if a.reverse:                                  # 두 번째 GPU 는 뒤에서부터 → 서로 덜 부딪힘
            mine = mine[::-1]
    else:
        i_sh, n_sh = (int(x) for x in a.shard.split("/"))
        mine = [bi for bi in range(len(blocks)) if bi % n_sh == i_sh]
    left = [bi for bi in mine if not os.path.exists(_part(bi))]
    print(f"전체 {len(rows)}클립 · 조각 {len(blocks)}개 · 남은 조각 {len(left)}개 · 방식 {a.shard}", flush=True)
    E = C = pool = None
    t0 = time.time(); done_clips = 0

    def run_batch(b):
        """한 묶음 → [(r, um, st, q)]. GPU 메모리가 넘치면 반으로 나눠 다시(다른 작업과 같은 카드를 나눠 쓸 때)"""
        mf = list(pool.map(lambda r: load_mf(r["path"]), b))
        ok = [(r, m, f0) for r, (m, f0) in zip(b, mf) if m is not None and len(m) > 4]
        if not ok:
            return []
        try:
            fs = E.feats([m for _, m, _ in ok])
            st = E.states([f0 for _, _, f0 in ok], [len(m) for _, m, _ in ok]) if E.ast is not None else None
            qs = E.quality() if E.mos is not None else [None] * len(ok)
            out = []
            for k, ((r, m, _), f) in enumerate(zip(ok, fs)):
                u = assign(f.to(E.dev), C).cpu().numpy().astype(np.uint16)
                out.append((r, to_mel_rate(u, len(m)), None if st is None else st[k], qs[k]))
            return out
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(b) == 1:
                print(f"  [메모리 부족] 건너뜀: {b[0]['path']}", flush=True)
                return []
            h = len(b) // 2
            time.sleep(5)
            return run_batch(b[:h]) + run_batch(b[h:])

    while True:
        progressed = False
        for bi in mine:
            if os.path.exists(_part(bi)) or not _claim(bi):
                continue
            if E is None:
                E = Ears(a.dev, states=not a.no_states)
                C = torch.from_numpy(np.load(CENT)).to(E.dev)
                from concurrent.futures import ThreadPoolExecutor
                pool = ThreadPoolExecutor(6)
            try:
                paths, lens, units, sts, mos_ = [], [], [], [], []
                for b in batches_of(blocks[bi], a.frames):
                    for r, um, st, q in run_batch(b):
                        paths.append(r["path"]); lens.append(len(um)); units.append(um)
                        mos_.append(-1.0 if q is None else q)
                        if st is not None:
                            sts.append(st)
                tmp = os.path.join(OUT, f"part_{bi:05d}.tmp.npz")
                from soma_flow.models.voice_states import C as NC
                np.savez(tmp, paths=np.array(paths), lens=np.array(lens, np.int64),
                         units=np.concatenate(units) if units else np.zeros(0, np.uint16),
                         states=np.concatenate(sts) if sts else np.zeros((0, NC), np.uint8),
                         mos=np.array(mos_, np.float32))
                os.replace(tmp, _part(bi))
            finally:
                _release(bi)
            progressed = True
            done_clips += len(paths)
            el = time.time() - t0
            n_done = sum(os.path.exists(_part(x)) for x in range(len(blocks)))
            print(f"조각 {bi} 끝 ({a.dev}) · 전체 {n_done}/{len(blocks)} · 이번 창 {done_clips}클립 · {el / 60:.1f}분 · "
                  f"클립당 {el / max(1, done_clips) * 1000:.0f}ms", flush=True)
        missing = [bi for bi in mine if not os.path.exists(_part(bi))]
        if not missing:
            print("이 창이 볼 조각 모두 끝", flush=True)
            return
        if not (auto and a.wait):
            if not progressed:
                return
            continue
        if not progressed:
            print(f"남이 맡은 조각 {len(missing)}개 기다리는 중", flush=True)
            time.sleep(60)


def cmd_merge(a):
    parts = sorted(glob.glob(os.path.join(OUT, "part_*.npz")))
    parts = [p for p in parts if ".tmp." not in p]
    idx, chunks, schunks, off, qual = {}, [], [], 0, {}
    for p in parts:
        d = np.load(p, allow_pickle=False)
        u, lens = d["units"], d["lens"]
        s = 0
        for path, n in zip(d["paths"].tolist(), lens.tolist()):
            idx[path] = [off + s, n]; s += n
        chunks.append(u); off += len(u)
        if "mos" in d.files:
            for path, q in zip(d["paths"].tolist(), d["mos"].tolist()):
                if q >= 0:
                    qual[path] = round(q, 3)
        st = d["states"] if "states" in d.files else None
        if st is None or len(st) != len(u):
            from soma_flow.models.voice_states import C as NC
            st = np.zeros((len(u), NC), np.uint8)
        schunks.append(st)
    U = np.concatenate(chunks) if chunks else np.zeros(0, np.uint16)
    np.save(UNITS + ".tmp.npy", U); os.replace(UNITS + ".tmp.npy", UNITS)
    json.dump(idx, open(INDEX + ".tmp", "w", encoding="utf-8")); os.replace(INDEX + ".tmp", INDEX)
    S = np.concatenate(schunks) if schunks else np.zeros((0, 8), np.uint8)
    np.save(STATES + ".tmp.npy", S); os.replace(STATES + ".tmp.npy", STATES)
    calibrate(S)
    json.dump(qual, open(QUAL + ".tmp", "w", encoding="utf-8")); os.replace(QUAL + ".tmp", QUAL)
    if qual:
        v = np.array(list(qual.values()))
        print(f"음질: {len(qual)}클립 · 중앙값 {np.median(v):.2f} · 상위 5% {np.percentile(v, 95):.2f}", flush=True)
    rows = all_rows()
    print(f"합침: 조각 {len(parts)}개 · 클립 {len(idx)}/{len(rows)} · 프레임 {len(U)} ({len(U) * HOP / SR / 3600:.1f}시간)", flush=True)


def cmd_check(a):
    U = np.load(UNITS, mmap_mode="r"); idx = json.load(open(INDEX, encoding="utf-8"))
    h = np.bincount(np.asarray(U[:min(len(U), 20_000_000)]), minlength=K)
    p = h / h.sum()
    ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    by = {}
    for r in all_rows():
        by.setdefault(r["src"], [0, 0]); by[r["src"]][1] += 1; by[r["src"]][0] += r["path"] in idx
    print("원천별 덮음:", {k: f"{v[0]}/{v[1]}" for k, v in by.items()})
    print(f"단위 엔트로피 {ent:.2f}비트 (최대 {np.log2(K):.0f}) · 안 쓰인 단위 {int((h == 0).sum())}개")


def cmd_probe(a):
    """목소리 상태 판별 시험: 방송·구어·감정 클립 a.n 개 → 채널마다 점수 높은 구간 5개를 wav 로 저장 + 보고서."""
    import soundfile as sf
    from soma_flow.models.voice_states import CH
    rows = [r for r in all_rows() if 80 < r["nf"] < 900]
    pick = {"random": lambda r: r["src"] in ("stream", "kspon", "v6", "v5"),
            "laugh": lambda r: "[웃음]" in r["text"] or "[킥킥]" in r["text"],
            "sad": lambda r: r["emo"] == 2,
            "sigh": lambda r: "[한숨]" in r["text"] or "[숨]" in r["text"]}[a.pick]
    rows = [r for r in rows if pick(r)]
    print(f"고른 방식 {a.pick}: 후보 {len(rows)}개", flush=True)
    random.Random(1).shuffle(rows)
    rows = rows[:a.n]
    E = Ears(a.dev, states=True)
    od = os.path.join(workdir("flow"), "samples", "states_probe", a.pick)
    os.makedirs(od, exist_ok=True)
    rec = []                                     # (채널, 점수, 경로, 시작 프레임, 소리)
    t0 = time.time()
    for b in batches_of(rows, a.frames):
        mf = [load_mf(r["path"]) for r in b]
        ok = [(r, m, f0) for r, (m, f0) in zip(b, mf) if m is not None and len(m) > 8]
        if not ok:
            continue
        E.feats([m for _, m, _ in ok])
        st = E.states([f0 for _, _, f0 in ok], [len(m) for _, m, _ in ok])
        for (r, m, _), S, w in zip(ok, st, E.last_w16):
            x = S.astype(np.float32) / 255
            for c in range(x.shape[1]):
                j = int(x[:, c].argmax())
                rec.append((c, float(x[j, c]), r["path"], j, w, float((x[:, c] > 0.3).mean())))
    print(f"클립 {len(rows)}개 · {time.time() - t0:.0f}초", flush=True)
    rep = {}
    for c, name in enumerate(CH):
        rr = sorted([x for x in rec if x[0] == c], key=lambda x: -x[1])
        vals = np.array([x[1] for x in rec if x[0] == c] or [0])
        rep[name] = dict(clips_over_0_3=int((vals > 0.3).sum()), clips_over_0_5=int((vals > 0.5).sum()),
                         top=[dict(score=round(x[1], 3), path=x[2], frame=x[3]) for x in rr[:5]])
        for k, x in enumerate(rr[:5]):
            sf.write(os.path.join(od, f"{name}_{k}_{x[1]:.2f}.wav"), x[4] / max(1e-4, np.abs(x[4]).max()) * .9, 16000)
    json.dump(rep, open(os.path.join(od, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: (v["clips_over_0_3"], v["clips_over_0_5"], v["top"][0]["score"] if v["top"] else 0) for k, v in rep.items()},
                     ensure_ascii=False), flush=True)
    print("들어 보기:", od, flush=True)


class Units:
    """학습용 조회: path → (nf,) int64 (없으면 None)"""

    def __init__(self):
        self.U = np.load(UNITS, mmap_mode="r")
        self.idx = json.load(open(INDEX, encoding="utf-8"))
        self.S = np.load(STATES, mmap_mode="r") if os.path.exists(STATES) else None
        self.Q = json.load(open(QUAL, encoding="utf-8")) if os.path.exists(QUAL) else None
        self.lo = self.hi = None
        if self.S is not None and os.path.exists(CALIB):
            from soma_flow.models.voice_states import CH
            c = json.load(open(CALIB, encoding="utf-8"))
            self.lo = np.array([c[n]["lo"] for n in CH], np.float32); self.hi = np.array([c[n]["hi"] for n in CH], np.float32)

    def get_states(self, path):
        """(nf, C) float 0~1 (눈금 맞춤). 없으면 None"""
        e = self.idx.get(path)
        if e is None or self.S is None:
            return None
        x = np.asarray(self.S[e[0]:e[0] + e[1]], np.float32) / 255
        if self.lo is not None:
            x = np.clip((x - self.lo) / (self.hi - self.lo), 0, 1)
        return x

    def get(self, path):
        e = self.idx.get(path)
        if e is None:
            return None
        return np.asarray(self.U[e[0]:e[0] + e[1]], np.int64)


def available():
    return os.path.exists(UNITS) and os.path.exists(INDEX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "extract", "merge", "check", "probe"])
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--clips", type=int, default=3000)
    ap.add_argument("--max-frames", type=int, default=1_500_000)
    ap.add_argument("--frames", type=int, default=3000, help="한 번에 소리 낼 멜 프레임(패딩 포함)")
    ap.add_argument("--shard", default="auto", help="auto = 여러 GPU 가 조각을 나눠 맡음 · i/n = 정해진 몫")
    ap.add_argument("--wait", action="store_true", help="auto: 남이 맡은 조각까지 끝날 때까지 기다림")
    ap.add_argument("--reverse", action="store_true", help="auto: 뒤 조각부터")
    ap.add_argument("--force", action="store_true", help="fit: 있어도 다시")
    ap.add_argument("--no-states", action="store_true", help="목소리 상태(AST) 측정 끄기")
    ap.add_argument("--n", type=int, default=300, help="probe: 시험할 클립 수")
    ap.add_argument("--pick", default="random", choices=["random", "laugh", "sad", "sigh"])
    a = ap.parse_args()
    dict(fit=cmd_fit, extract=cmd_extract, merge=cmd_merge, check=cmd_check, probe=cmd_probe)[a.cmd](a)


if __name__ == "__main__":
    main()
