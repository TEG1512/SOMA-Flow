"""SOMA Flow V8 말하는 법 학습(Speaker8: v7 에서 이어받음 + 음표 입구(SVS) · 몸 CFG · A1/A2/A3/A6 수정). 꺼져도 이어서.
가창 004 음표(sing.notes004) 구절을 "svs" 원천으로 섞는다.
사용: python -m soma_flow.training.train_speaker [--dev cuda:0] [--eval-dev cuda:1] [--steps 300000] [--frames 6000]

데이터: v6b 와 같은 원천·가중치(스튜디오·감정·구어·방송·증강·소마 자기 학습·다국어) + 조절값 + 문맥.
손실 = 정렬(MAS) + 회귀 길이·음높이·세기 + 멜 복원(L1, 디코더·포스트넷)
       + 운율 flow([길이, 음높이, 세기] 한 덩어리, 확률적)                         ← 1번(확률적 예측기)
       + HuBERT 단위 교차 엔트로피(인코더 펼침 0.5 + 디코더 중간층 1.0) × --unit-w   ← 2번(의미 보조 정답)
멜 정규화(mnorm)·몸 정규화(bnorm)는 v6b(없으면 v6a) 것을 그대로 쓴다 → 보코더 짝·flow 가 같은 눈금."""
import argparse
import os
from soma_flow.paths import workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from soma_flow.data.audio_spec import COLLOQ_DIR as KS, HI_BIN, MULTI_DIR as V5
from soma_flow.models.acoustic import NMEL, mas
from soma_flow.training.legacy_train_v2 import CK, ROOT, batches, collate, load_rows, prefetch
from soma_flow.training.legacy_train_kspon import kspon_rows
from soma_flow.training.legacy_train_v5 import v5_rows
from soma_flow.training import legacy_train_v6 as T6
from soma_flow.training.legacy_train_v6 import AUG, AUGLO, STREAM, V6, WEIGHTS, aug_rows, v6_rows

from soma_flow.models import ssl_units as SU
from soma_flow.models.speaker import Speaker8, note_vec
from soma_flow.articulatory import features as AR
from soma_flow.models.speaker_core import ProsodyFlow, Speaker7, add_weak_laugh, frame_to_phone, n_params, qual_batch, states_batch
import os

HERE = workdir("v8")
SMOKE = os.environ.get("LUNA_V8_SMOKE") == "1"
SMOKE_DIR = os.path.join(SOMA_DATA_ROOT, "v8_smoke")
SMOKE_OK = os.path.join(CK, "v8_smoke_ok.json")
LP = os.path.join(SMOKE_DIR if SMOKE else CK, "v8_latest.pt")
OUT = os.path.join(SMOKE_DIR if SMOKE else CK, "base_v8.pt")
INIT = os.path.join(CK, "base_v7.pt")
LOG, EVAL = (os.path.join(SMOKE_DIR, "log.jsonl"), os.path.join(SMOKE_DIR, "eval.jsonl")) if SMOKE else (os.path.join(HERE, "v8_log.jsonl"), os.path.join(HERE, "v8_eval_log.jsonl"))
NOTES = os.path.join(SOMA_DATA_ROOT, r"sing_v5_notes004")
SMP = os.path.join(HERE, "samples"); os.makedirs(SMP, exist_ok=True)
EVAL_LINES = [("안녕하세요, 저는 소마예요.", 0, 1, 1), ("헐, 방금 그거 봤어? 나 완전 놀랐잖아!", 4, 2, 1),
              ("아니 근데 이건 좀 아니지 않아?", 0, 1, 2), ("와, 채팅 고마워~ 다들 밥은 먹었어?", 1, 2, 1),
              ("그건 너무 슬픈 이야기야.", 2, 2, 2), ("음… 그러니까, 내 말은 그게 아니라.", 0, 1, 2)]


def norm_source():
    for n in ("base_v6b.pt", "base_v6a.pt", "base_v6.pt"):
        p = os.path.join(CK, n)
        if os.path.exists(p):
            return p
    raise FileNotFoundError("base_v6b/v6a/v6 가 없습니다 — 멜·몸 정규화 값을 가져올 곳")


def step_loss7(M, ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style, units=None, K=NMEL, unit_w=0.1, states=None, notes=None):
    g = M.cond(bv, emo, inten, style)
    h, pad = M.encode(ids, pos, g)
    mu = M.prior(h).float()[..., :K]
    xf = x.float(); xk = xf[..., :K]
    logp = -0.5 * ((xk ** 2).sum(-1)[:, None, :] - 2 * torch.einsum("bnd,btd->bnt", mu, xk) + (mu ** 2).sum(-1)[..., None]) / K
    logp = logp.masked_fill(~((~pad)[..., None] & (~fpad)[:, None, :]), -1e4)
    with torch.no_grad():
        path = mas(logp, nx, ny)
    l_align = -(logp * path).sum() / ny.sum()
    dur = path.sum(2).long()
    if states is not None:                      # 목소리 상태: 프레임 → 음소(정렬 평균) → 길이·억양·세기·멜 모두에 들어감
        Ts = min(states.shape[1], path.shape[2])
        M._state_ph = frame_to_phone(path[..., :Ts], states[:, :Ts].float())
    add_weak_laugh(M, ids)                      # 받아쓰기 [웃음]·[킥킥] 주변 '웃으며' 0.5
    hs_d = M.with_state(h.detach())
    ld = M.dur(hs_d + g[:, None].detach(), pad)[..., 0].float()
    l_dur = F.mse_loss(ld[~pad], torch.log1p(dur.float())[~pad])
    d = dur.float().clamp(min=1)
    # A2: 음높이 정답은 유성 프레임만 평균, 유성 없는 음소는 음높이 손실에서 뺌
    pvw = torch.einsum("bnt,bt->bn", path, vu.float())
    pt = torch.where(pvw > 0, torch.einsum("bnt,bt->bn", path, pz * vu.float()) / pvw.clamp(min=1e-6),
                     torch.einsum("bnt,bt->bn", path, pz) / d)
    vmask = (pvw > 0) & (~pad)
    if getattr(M, "_artic_frames", None) is not None:   # 발성 기관: 프레임 → 음소
        Ta = min(M._artic_frames.shape[1], path.shape[2])
        M._artic_ph = frame_to_phone(path[..., :Ta], M._artic_frames[:, :Ta].float())
    if notes is not None:                       # SVS: 프레임 음표 → 음소 음표(정렬 평균)
        Tn = min(notes.shape[1], path.shape[2])
        nf_ = notes[:, :Tn].float(); hn = (nf_ > 0).float()
        cnt = torch.einsum("bnt,bt->bn", path[..., :Tn], hn)
        mid = torch.einsum("bnt,bt->bn", path[..., :Tn], nf_) / cnt.clamp(min=1e-6)
        M._note_ph = note_vec(mid, (cnt > 0).float())
    full = K == NMEL
    et = torch.einsum("bnt,bt->bn", path, xf.mean(-1)) / d if full else None
    hv, pp, ep = M.variance(h, pad, g, pt, et)
    l_var = F.mse_loss(pp.float()[vmask], pt[vmask]) + (F.mse_loss(ep.float()[~pad], et[~pad]) if full else 0.)
    # 확률적 운율: 정답 [길이, 음높이, 세기] 분포를 flow 로 (인코더로는 흘리지 않음 — 회귀 예측기와 같은 원칙)
    x1 = ProsodyFlow.target(dur, pt, et, pad)
    l_pros = M.pros.loss(x1, M.with_note(hs_d).float(), g.detach().float(), pad, M.kind_for(ids), has_energy=full)
    xe, pad2, inp = M.expand(hv, dur)
    y1, y2 = M.decode(xe, pad2, inp, g)
    L = min(y1.shape[1], xf.shape[1])
    m = (~fpad[:, :L])[..., None].float()
    den = m.sum() * K
    l_rec = (((y1[:, :L, :K].float() - xk[:, :L]).abs() * m).sum() + ((y2[:, :L, :K].float() - xk[:, :L]).abs() * m).sum()) / den
    total = l_align + l_dur + l_var + 2 * l_rec + l_pros
    parts = dict(align=l_align.item(), dur=l_dur.item(), var=float(l_var), rec=l_rec.item(), pros=l_pros.item())
    if units is not None and unit_w > 0:
        tgt = units[:, :L]
        if (tgt >= 0).any():
            le = F.cross_entropy(M.unit_enc(xe[:, :L]).float().reshape(-1, M.unit_enc.out_features), tgt.reshape(-1), ignore_index=-100)
            lm = F.cross_entropy(M.unit_dec(M._mid[:, :L]).float().reshape(-1, M.unit_dec.out_features), tgt.reshape(-1), ignore_index=-100)
            total = total + unit_w * (0.5 * le + lm)
            with torch.no_grad():
                acc = (M.unit_dec(M._mid[:, :L]).argmax(-1) == tgt)[tgt >= 0].float().mean()
            parts.update(u_enc=le.item(), u_dec=lm.item(), u_acc=acc.item())
    af = getattr(M, "_artic_frames", None)
    if af is not None and hasattr(M, "art_dec") and M._mid is not None:
        Ta = min(af.shape[1], L, M._mid.shape[1]); tg = af[:, :Ta].float()
        am = ((tg[..., 15] > .5) & (tg[..., 9] > .5) & (~fpad[:, :Ta])).float()          # 궤적이 주어진 유성 프레임
        cm = (tg[..., :9] != 0).float() * am[..., None]
        if cm.sum() > 0:
            l_art = (((M.art_dec(M._mid[:, :Ta]).float() - tg[..., :9]) ** 2) * cm).sum() / cm.sum()
            total = total + ART_W * l_art; parts["art"] = l_art.item()
    if ANCHOR is not None and not notes_batch(notes):                                    # 말하기 배치: 운율 모듈을 v7 에 묶음
        num = sum(((p - p0) ** 2).sum() for p, p0 in ANCHOR); den = sum((p0 ** 2).sum() for _, p0 in ANCHOR)
        l_anc = num / den.clamp(min=1e-8); total = total + ANCHOR_W * l_anc; parts["anchor"] = float(l_anc)
    M._mid = None
    M._state_ph = None
    M._note_ph = None
    M._artic_ph = None
    return total, parts


ART_W, ANCHOR_W = 0.2, 50.0
ANCHOR = None


def notes_batch(n):
    return n is not None and bool((n > 0).any())


def set_anchor(M):
    """SVS 가 말 억양에 섞이지 않게: 운율 모듈(길이·음높이·세기 예측, 운율 flow)의 v7 값을 기억해 말하기 배치에서 멀어지지 않게.
    음표 입구(note)는 묶지 않음 → 노래 운율은 음표 쪽으로 배운다."""
    global ANCHOR
    ANCHOR = [(p, p.detach().clone()) for n in ("dur", "pitch", "energy", "pros") for p in getattr(M, n).parameters()]


def evaluate(M, mnorm, bnorm, dev, eval_dev, step):
    from soma_flow.evaluation.judge import judge
    from soma_flow.synthesis.infer import synth_with
    import soundfile as sf
    M.eval()
    waves, texts = [], []
    for i, (t, e, st, it) in enumerate(EVAL_LINES):
        torch.manual_seed(i)
        w = synth_with(M, mnorm, bnorm, t, e, it, st, dev, flow=None, clean=True)
        sf.write(os.path.join(SMP, f"v8_{step:07d}_{i}.wav"), w, 44100)
        waves.append(w); texts.append(re.sub(r"[~…]", "", t))
    M.train()
    torch.cuda.empty_cache()
    r = judge(waves, texts, eval_dev)
    rec = dict(step=step, mos=round(float(np.mean(r["mos"])), 3), cer=round(float(np.mean(r["cer"])), 3),
               heard=r["heard"][:3], t=time.strftime("%H:%M:%S"))
    open(EVAL, "a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("[점검]", rec, flush=True)


def svs_rows(body):
    """가창 004 + 음표(sing.notes004 index ok) → 말하기 학습 행 형식"""
    import hashlib
    from soma_flow.text.korean import to_ids
    from soma_flow.models.unified_flow import SING_DIR
    ip = os.path.join(NOTES, "index.jsonl")
    if not os.path.exists(ip):
        print("[SVS] 음표 색인 없음 → svs 원천 끔", flush=True)
        return []
    ok = {}
    for l in open(ip, encoding="utf-8"):
        x = json.loads(l)
        if x.get("ok") and x.get("err_st", 9) < 0.7:
            ok[x["id"]] = x
    sb = json.load(open(os.path.join(SING_DIR, "body_vectors.json")))
    body.update({k: np.array(v, np.float32) for k, v in sb.items() if k.startswith("004/")})
    out = []
    for l in open(os.path.join(SING_DIR, "manifest.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r.get("src") != "aihub004" or r["id"] not in ok or r["spk"] not in body:
            continue
        npth = os.path.join(NOTES, hashlib.md5(r["id"].encode("utf-8")).hexdigest()[:20] + ".npz")
        try:
            z = np.load(npth)
            text = "".join(str(t) for t in z["syl"])
        except Exception:
            continue
        if len(text) < 2:
            continue
        ids, pos = to_ids(text)
        if not (len(ids) + 2 < r["nf"] < 1400 and r["nf"] / len(ids) < 40):
            continue
        out.append(dict(id=r["id"], text=text, spk=r["spk"], emo=0, inten=1, style=4, path=r["path"], nf=r["nf"],
                        ids=ids, pos=pos, band=r.get("band", 127), notes=npth))
    n004 = len(out)
    # 다국어 악보 노래 데이터(음표가 녹음 시각에 맞춰 전처리된 데이터). 한·영·일 = 기존 기호, 그 밖 = IPA 특징 경로
    import glob as _g
    from soma_flow.text.ipa import KIND_BOUND, coverage, tokens
    from soma_flow.text.korean import ID
    LC = dict(Korean="ko", English="en", Japanese="ja", Chinese="cmn", French="fr", German="de", Italian="it",
              Russian="ru", Spanish="es")
    per = {}
    svs_dirs = [os.path.join(SOMA_DATA_ROOT, "svs_ko")] + sorted(_g.glob(os.path.join(SOMA_DATA_ROOT, "svs", "*")))
    for gd in svs_dirs:
        gr, gb = os.path.join(gd, "rows.jsonl"), os.path.join(gd, "body_vectors.json")
        if not (os.path.exists(gr) and os.path.exists(gb)):
            continue
        body.update({k: np.array(v, np.float32) for k, v in json.load(open(gb)).items()})
        for l in open(gr, encoding="utf-8"):
            r = json.loads(l)
            lang = LC.get(r.get("lang", "Korean"), "ko")
            if r["spk"] not in body or len(r["text"]) < 2:
                continue
            row = dict(id=r["id"], text=r["text"], spk=r["spk"], emo=0, inten=1, style=4, path=r["path"], nf=r["nf"],
                       band=127, notes=r["notes"], lang=lang)
            try:
                if lang in ("ko", "en", "ja"):
                    row["ids"], row["pos"] = to_ids(r["text"])
                else:
                    tk = tokens(r["text"], lang)
                    try:                        # GTSinger 라벨 음소(ph) 로도 만들어 보고, IPA 표가 더 많이 알아보는 쪽을 쓴다
                        ph = [str(x) for x in np.load(r["notes"])["ph"]]
                        tk2 = tokens(r["text"], lang, ipa=" ".join(p.replace(" ", "") for p in ph if p and p not in ("<AP>", "<SP>")))
                        if coverage(tk2)[0] > coverage(tk)[0] + 0.02:
                            tk = tk2; per["ph_" + lang] = per.get("ph_" + lang, 0) + 1
                    except Exception:
                        pass
                    ids, kind, known, feat = [], [], [], []
                    for t in tk:
                        if t["kind"] == KIND_BOUND and t["ipa"] in ID:
                            ids.append(ID[t["ipa"]]); known.append(1)
                        else:
                            ids.append(ID["_"]); known.append(0)
                        kind.append(int(t["kind"])); feat.append(np.round(t["feat"], 3).tolist())
                    row.update(ids=ids, pos=[list(t["pos"]) for t in tk], kind=kind, known=known, feat=feat)
            except Exception:
                continue
            if not (len(row["ids"]) + 2 < r["nf"] < 1400 and r["nf"] / len(row["ids"]) < 40):
                continue
            out.append(row); per[lang] = per.get(lang, 0) + 1
    print(f"[SVS] 음표 붙은 노래 구절 {len(out)}개 (가창 004 {n004} · GTSinger {per})", flush=True)
    return out


def smoke(a):
    """S1 사전 시험: 일부 기관 값으로 실제 GPU 에서 400단계 → 손실이 유한하고 art·anchor 항목이 기록되는지. 실패하면 학습을 시작하지 않는다."""
    import shutil
    import subprocess
    import sys as _s
    shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    print("[사전 시험] S1 400단계 시험 시작", flush=True)
    r = subprocess.run([_s.executable, "-u", "-m", "soma_flow.training.train_speaker", "--dev", a.dev, "--eval-dev", a.eval_dev, "--steps", "400",
                        "--eval-every", "0"], env=dict(os.environ, LUNA_V8_SMOKE="1"))
    lp = os.path.join(SMOKE_DIR, "log.jsonl")
    recs = [json.loads(l) for l in open(lp, encoding="utf-8")] if os.path.exists(lp) else []
    vals = [v for rr in recs for k, v in rr.items() if isinstance(v, float)]
    keys = {k for rr in recs for k in rr}
    has_art, has_anc = any(k.endswith("_art") for k in keys), any(k.endswith("_anchor") for k in keys)
    finite = bool(vals) and all(np.isfinite(vals))
    rep = dict(code=r.returncode, records=len(recs), finite=finite, art=has_art, anchor=has_anc, last=recs[-1] if recs else None,
               t=time.strftime("%Y-%m-%d %H:%M"))
    ok = r.returncode == 0 and len(recs) >= 2 and finite and has_art and has_anc
    print("[사전 시험]", "통과" if ok else "실패", json.dumps(rep, ensure_ascii=False), flush=True)
    if not ok:
        json.dump(rep, open(os.path.join(HERE, "v8_smoke_fail.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        sys.exit("사전 시험 실패 — soma_v8/v8_smoke_fail.json 확인")
    json.dump(rep, open(SMOKE_OK, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    shutil.rmtree(SMOKE_DIR, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--eval-dev", default="cuda:1")
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--frames", type=int, default=int(os.environ.get("LUNA_V7_FRAMES", "6000")))
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--svs-w", type=float, default=1.5, help="SVS 원천 뽑힘 가중치")
    ap.add_argument("--unit-w", type=float, default=0.1)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--n-enc", type=int, default=6)
    ap.add_argument("--n-dec", type=int, default=6)
    ap.add_argument("--ctl-drop", type=float, default=0.25)
    ap.add_argument("--state-drop", type=float, default=0.2, help="목소리 상태를 클립째 지우는 비율(상태 없이도 말하게)")
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.dev)
    import subprocess, sys as _s
    if SMOKE:
        os.makedirs(SMOKE_DIR, exist_ok=True)
        if not os.path.exists(AR.STATS):              # 사전 시험: 일부 클립으로 기관 통계
            subprocess.run([_s.executable, "-u", "-m", "soma_flow.articulatory.features", "extract", "--workers", "10", "--limit", "4000"], check=True)
    else:
        if not os.path.exists(SMOKE_OK):
            smoke(a)
        if not os.path.exists(AR.DONE):               # 저자 지정: 전체 추출·통계가 끝난 뒤에 학습 시작
            import psutil, time as _t
            fl = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
            while not os.path.exists(AR.DONE):
                busy = any("soma_flow.articulatory.features" in " ".join(p.info["cmdline"] or []) and "extract" in " ".join(p.info["cmdline"] or [])
                           for p in psutil.process_iter(["cmdline"]))
                if not busy:
                    subprocess.Popen([_s.executable, "-u", "-m", "soma_flow.articulatory.features", "extract", "--workers", "14"], creationflags=fl,
                                     stdout=open(os.path.join(HERE, "artic_extract_run.log"), "ab"), stderr=subprocess.STDOUT)
                print(f"기다립니다: 발성 기관 전체 추출 ({_t.strftime('%H:%M')})", flush=True)
                _t.sleep(300)
            print("발성 기관 전체 추출 끝", flush=True)
        if os.path.getmtime(AR.STATS) < os.path.getmtime(AR.DONE):   # 통계가 일부 클립(사전 시험) 것이면 전체로 다시
            subprocess.run([_s.executable, "-u", "-m", "soma_flow.articulatory.features", "stats"], check=True)
            print("발성 기관 통계를 전체 데이터로 다시 계산", flush=True)
    AR._ST.clear()
    print(f"발성 기관 입구: 통계 {'있음' if AR._stats() else '없음'}", flush=True)
    T6.FT = __import__("soma_flow.models.acoustic", fromlist=["feat_table"]).feat_table()
    ns = torch.load(norm_source(), map_location=dev, weights_only=False)
    mnorm = tuple(t.to(dev) for t in ns["mnorm"]); bnorm = tuple(t.to(dev) for t in ns["bnorm"])
    M = Speaker8(a.d, a.heads, a.n_enc, a.n_dec).to(dev)
    if not os.path.exists(LP) and os.path.exists(INIT):
        miss = M.load_state_dict(torch.load(INIT, map_location=dev, weights_only=False)["M"], strict=False)
        set_anchor(M)
        print(f"v7 에서 이어받음 · 새로 배우는 층 {sorted({k.split('.')[0] for k in miss.missing_keys})}", flush=True)
    if ANCHOR is None and os.path.exists(INIT):                     # 이어서 실행해도 기준은 v7 값
        _sd = torch.load(INIT, map_location=dev, weights_only=False)["M"]
        globals()["ANCHOR"] = [(p_, _sd[n_].to(dev).float()) for n_, p_ in M.named_parameters()
                               if n_.split(".")[0] in ("dur", "pitch", "energy", "pros") and n_ in _sd]
    print(f"Speaker8 파라미터 {n_params(M)}M (운율 flow {n_params(M.pros)}M) · 정규화 출처 {os.path.basename(norm_source())}", flush=True)

    from soma_flow.models import controls as CTLM
    from soma_flow.models import context_embed as CXM
    assert CTLM.NC == 12 and CXM.DIM == 384
    CT, CST = CTLM.load()
    CST = tuple(torch.tensor(x, device=dev) for x in CST)
    CX = CXM.load()
    pp = CXM.OUT.replace(".npz", "_prev.json")
    PREV = json.load(open(pp, encoding="utf-8")) if os.path.exists(pp) else {}
    UN = SU.Units() if SU.available() else None
    print(f"조절값 {len(CT)}클립 · 문장 뜻 {len(CX)}개 · HuBERT 단위 {'%d클립' % len(UN.idx) if UN else '없음(단위 손실 끔)'}"
          f" · 목소리 상태 {'있음' if UN is not None and UN.S is not None else '없음'}", flush=True)

    if UN is not None and UN.Q:
        M.q_ref.fill_(float(np.percentile(list(UN.Q.values()), 95)))
    print(f"음질 점수 {'%d클립 · 합성 기준 %.2f' % (len(UN.Q), float(M.q_ref)) if UN is not None and UN.Q else '없음(음질 입구는 기준값만)'}", flush=True)
    opt = torch.optim.AdamW(M.parameters(), a.lr, betas=(.9, .98), weight_decay=1e-2)
    step = 0
    if os.path.exists(LP):
        s = torch.load(LP, map_location=dev, weights_only=False)
        M.load_state_dict(s["M"]); opt.load_state_dict(s["opt"]); step = s["step"]
        print("이어서:", step, flush=True)

    body = {k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(ROOT, "body_vectors.json"))).items()}
    for d in (KS, V5, V6, AUG, AUGLO, STREAM, os.path.join(V6, "soma_self")):
        bp = os.path.join(d, "body_vectors.json")
        if os.path.exists(bp):
            body.update({k: np.array(v, np.float32) for k, v in json.load(open(bp)).items()})
    spk = sorted(k for k in body if k.startswith("014/") or k.startswith("133/"))
    val = set(spk[3::45])
    groups = dict(studio=[r for r in load_rows() if r["spk"] in body and r["spk"] not in val],
                  kspon=[r for r in kspon_rows() if r["spk"] in body] if os.path.exists(os.path.join(KS, "manifest.jsonl")) else [])
    for k, v in v5_rows().items():
        groups[k] = [r for r in v if r["spk"] in body]
    for k, v in v6_rows().items():
        groups.setdefault(k, []).extend(r for r in v if r["spk"] in body)
    for name, d in (("stream", STREAM),):                 # 11/24: 증강(aug·auglo)·소마 자기학습(v6a 합성) 제외
        if os.path.exists(os.path.join(d, "manifest.jsonl")):
            groups[name] = aug_rows(body, d)
    _nv = [r for k in ("kspon", "stream") for r in groups.get(k, []) if re.search(r"\[(숨|음|킥킥|한숨)\]", r.get("text", ""))]
    if _nv:
        groups["nv"] = _nv
    groups["svs"] = svs_rows(body)
    groups = {k: v for k, v in groups.items() if len(v) >= 50}
    print("원천별 문장:", {k: len(v) for k, v in groups.items()}, flush=True)
    names = list(groups); w = np.array([a.svs_w if k == "svs" else WEIGHTS.get(k, 1.) for k in names]); w = w / w.sum()
    lr = lambda s: a.lr * min(1.0, s / a.warmup) * max(.05, 0.5 * (1 + np.cos(np.pi * min(1.0, s / a.steps))))
    rng = random.Random(step)

    def stream():
        its = {k: iter(()) for k in names}
        while True:
            k = names[int(np.searchsorted(np.cumsum(w), rng.random()))]
            b = next(its[k], None)
            if b is None:
                its[k] = iter(batches(groups[k], a.frames)); b = next(its[k])
            yield k, b

    def prep(item):
        k, b = item
        K = min(int(r.get("band") or (NMEL if k == "studio" else HI_BIN)) for r in b)
        batch = collate(b, mnorm, body, bnorm, dev)
        B, T = len(b), batch[2].shape[1]
        nt = None
        if k == "svs":
            nt = torch.zeros(B, T)
            for i, r in enumerate(b):
                z = np.load(r["notes"])
                for o0, o1, mm in zip(z["on"], z["off"], z["midi"]):
                    nt[i, int(o0):int(o1)] = float(mm)
            nt = nt.to(dev)
        v = torch.zeros(B, len(CST[0]), device=dev); m = torch.zeros_like(v)
        for i, r in enumerate(b):
            x = CT.get(r["path"])
            if x is not None:
                v[i] = ((torch.tensor(x, device=dev) - CST[0]) / CST[1]).clamp(-4, 4); m[i] = 1
        m = m * (torch.rand(B, 1, device=dev) >= a.ctl_drop) * (torch.rand_like(m) >= 0.1)
        c = torch.cat([v * m, m], 1)
        cur = torch.zeros(B, CXM.DIM); prv = torch.zeros(B, CXM.DIM); hp = torch.zeros(B, 1)
        for i, r in enumerate(b):
            e = CX.get(r.get("text"))
            if e is not None and random.random() >= 0.15:
                cur[i] = torch.from_numpy(e.astype(np.float32))
            pt_ = PREV.get(r.get("id"))
            if pt_ is not None and pt_ in CX and random.random() >= 0.3:
                prv[i] = torch.from_numpy(CX[pt_].astype(np.float32)); hp[i] = 1
        cx = torch.cat([cur, prv, hp], 1).to(dev)
        un = None
        if UN is not None:
            un = torch.full((B, T), -100, dtype=torch.long)
            for i, r in enumerate(b):
                u = UN.get(r["path"])
                if u is not None:
                    n = min(len(u), int(batch[6][i]), T)
                    un[i, :n] = torch.from_numpy(u[:n])
            un = un.to(dev)
        st = states_batch(UN, b, T, dev, drop=a.state_drop) if UN is not None and UN.S is not None else None
        qb = qual_batch(UN, b, dev, drop=0.15)
        av = AR.batch(b, T, dev)
        return k, K, batch, T6.extras(b, dev), c, cx, un, (st, qb, nt, av)

    logf = open(LOG, "a", encoding="utf-8"); t0 = time.time(); acc = {}; best = 9e9
    M.train()
    for k, K, batch, ex, cc, cxv, un, (stv, qb, ntv, avv) in prefetch(stream(), prep, depth=4, workers=3):
        if step >= a.steps:
            break
        for gr in opt.param_groups:
            gr["lr"] = lr(step + 1)
        M._extra, M._ctl, M._ctx, M._qual = ex, cc, cxv, qb
        M._body_drop = torch.rand(batch[0].shape[0], device=dev) < M.body_cfg_p
        M._artic_frames = avv
        with torch.autocast("cuda", torch.bfloat16, enabled=not a.fp32):
            loss, parts = step_loss7(M, *batch, units=un, K=K, unit_w=a.unit_w, states=stv, notes=ntv)
        M._extra = M._ctl = M._ctx = M._qual = M._body_drop = M._artic_frames = None
        if not torch.isfinite(loss):
            continue
        opt.zero_grad(set_to_none=True); loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)):
            continue
        opt.step(); step += 1
        a_ = acc.setdefault(k, {"n": 0}); a_["n"] += 1
        for n, v in parts.items():
            a_[n] = a_.get(n, 0) + v
        if step % 200 == 0:
            rec = dict(step=step, of=a.steps, lr=round(lr(step), 7), sps=round(200 / (time.time() - t0), 2), t=time.strftime("%H:%M:%S"))
            for g_, d in acc.items():
                rec.update({f"{g_}_{n}": round(v / d["n"], 4) for n, v in d.items() if n != "n"})
            acc = {}; t0 = time.time()
            logf.write(json.dumps(rec, ensure_ascii=False) + "\n"); logf.flush(); print(rec, flush=True)
            sr = rec.get("studio_rec")
            if sr is not None:
                if step > 6000 and sr > best * 1.3 + .05 and os.path.exists(LP):
                    s = torch.load(LP, map_location=dev, weights_only=False)
                    M.load_state_dict(s["M"]); opt.load_state_dict(s["opt"]); step = s["step"]; a.lr *= .5
                    best = 9e9; rng.seed(step * 7 + 13)                      # A6
                    print(f"[붕괴 감지] 되돌림 → {step}단계, 학습률 {a.lr}", flush=True)
                    continue
                best = min(best, sr)
        if step % 2000 == 0:
            torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=step, cfg=M.cfg), LP + ".tmp"); os.replace(LP + ".tmp", LP)
        if a.eval_every and step % a.eval_every == 0:
            try:
                evaluate(M, mnorm, bnorm, a.dev, a.eval_dev, step)
            except Exception as e:
                print("[점검 실패]", repr(e), flush=True)
                M.train()
    torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=step, cfg=M.cfg), LP)
    torch.save(dict(M=M.state_dict(), cfg=M.cfg, arch="v7", v8=True, svs=True, step=step, mnorm=ns["mnorm"], bnorm=ns["bnorm"],
                    ctl_mean=CST[0].cpu(), ctl_std=CST[1].cpu(), ctl_keys=CTLM.KEYS, ctx_model="intfloat/multilingual-e5-small",
                    has_ctl=True, has_ctx=True, nv_tokens=True, emo7=True, ipa=True, v6_steps=step, unit_w=a.unit_w,
                    units=dict(model="chinese-hubert-base", layer=SU.LAYER, k=SU.K) if UN else None,
                    langs=["ko", "ja", "en", "cmn", "vi", "th", "+ipa"]), OUT)
    print(f"완료: {OUT}", flush=True)


if __name__ == "__main__":
    main()
