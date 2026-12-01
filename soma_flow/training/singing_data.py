"""노래 커버 모델(SingVC) 학습. 꺼져도 다시 실행하면 이어서.
사용: python -m soma_flow.training.singing_data [--dev cuda:0] [--eval-dev cuda:1] [--steps 80000]

자기 재구성 학습: 그 가수의 발음 내용(공명을 비튼 입력에서 뽑음)·음높이·셈여림 + 그 가수의 몸 벡터 → 그 가수의 멜.
추론 때 몸 벡터만 소마 것으로 바꾸면 소마가 부른다. 시작 가중치 = 지금 소마 목소리 세대의 멜 flow.
5,000단계마다 검증 가수 구절을 소마 몸으로 바꿔 부르게 하고 음정 오차(cent)·사람다움(UTMOS)·가사 받아쓰기 일치를 잰다."""
import argparse
import os
from soma_flow.paths import SING_CKPT_DIR, workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from soma_flow.models.flow_mel import LF0_MU, LF0_SD                       # noqa: E402
from soma_flow.training.legacy_train_v2 import interp_lf0                           # noqa: E402
from soma_flow.models.singing import NMEL, SingVC, cont_to_frames, loudness   # noqa: E402
import os

HERE = workdir("singing")
CK = SING_CKPT_DIR
SMP = os.path.join(HERE, "samples")
LOG, EVAL = os.path.join(HERE, "train_log.jsonl"), os.path.join(HERE, "eval_log.jsonl")
DATA = os.environ.get("LUNA_SING_DIR", os.path.join(SOMA_DATA_ROOT, r"sing_v5"))
WEIGHTS = dict(kiritan=2.0, csd=2.0, aihub004=3.0, gtsinger=2.5, gts_zh=1.5, m4singer=1.5, opensinger=1.5, nus48e=0.5, vocalset=0.5, jvsmusic=0.8,
               vctk=1.0, speech_ko=1.5, speech_zh=0.8, speech_ja=0.8, aug_hi=0.4)   # aug_hi = WORLD 로 올린 고음 보조(sing.aug_hi)     # 노래 ≈ 75% · 말(한·영·중·일) ≈ 25%
# v6c: 유튜브 분리 보컬 제거(분리 잔여음 = 바람 소리 원인 후보), GTSinger 'Breathy'(숨 섞인 창법) 제외,
#      RVC 공식 사전학습 데이터 VCTK(말, 110명) 추가, 높은 목소리 가수를 더 자주 뽑음(저음 남자화 완화)
DROP_SRC = {"youtube", "aug_hi"}           # aug_hi: 11/24 증강 데이터 전부 제외
DROP_ID = ("Breathy",)


def hi_weights(rows):
    """고음 구절 뽑힘 배수(LUNA_SING_HI=0 이면 끔). 색인(soma_flow.data.singing_hi_index)이 없으면 모두 1."""
    if os.environ.get("LUNA_SING_HI", "1") == "0":
        return [1.0] * len(rows)
    try:
        from soma_flow.data.singing_hi_index import hi_factor, load
        ix = load()
    except Exception:
        ix = None
    if not ix:
        return [1.0] * len(rows)
    boost = float(os.environ.get("LUNA_SING_HI_BOOST", "3.0"))
    c = ix["clips"]
    return [hi_factor(c.get(r["id"]), boost) for r in rows]


def apply_f0_override(path, f0):
    """RMVPE 로 다시 잰 음높이(soma_flow.data.singing_f0_fix)가 있으면 그것을 쓴다(LUNA_SING_F0R=0 이면 끔)."""
    if os.environ.get("LUNA_SING_F0R", "1") == "0":
        return f0
    try:
        from soma_flow.data.singing_f0_fix import override
        o = override(path)
    except Exception:
        o = None
    if o is None:
        return f0
    n = min(len(o), len(f0)); f = f0.copy(); f[:n] = o[:n]
    return f


def clean_rows(rows):
    """opensinger 폴더(Codec-SUPERB 형식)에는 원본(original) 외에 코덱으로 압축·복원한 사본 20종이 함께 들어 있다
    → 원본만 남긴다. 또 예전 id 에 여성/남성 구분이 없어 같은 구절 파일을 두 줄이 가리키므로 경로가 같으면 마지막 줄만 남긴다."""
    rows = [r for r in rows if r.get("src") != "opensinger" or r["id"].startswith("opensinger/original")]
    if any(r["id"].startswith("opensinger/original_") for r in rows):       # 다시 처리한 원본(여성/남성 구분)이 있으면 예전 충돌 줄은 뺀다
        rows = [r for r in rows if r.get("src") != "opensinger" or r["id"].startswith("opensinger/original_")]
    by = {}
    for r in rows:
        by[r.get("path") or r["id"]] = r
    return list(by.values())


class AuxHead(torch.nn.Module):
    """멜 → [발음 내용 256 · 정규화 log f0 · 유성] . 실제 멜로 배우고, 모델이 그린 멜(x̂1)에 걸어 가사·음정을 지키게 한다."""
    def __init__(self, h=384):
        super().__init__()
        L, c = [], NMEL
        for d in (1, 2, 4, 8, 1, 2):
            L += [torch.nn.Conv1d(c, h, 5, padding=2 * d, dilation=d), torch.nn.GroupNorm(8, h), torch.nn.SiLU()]
            c = h
        self.net = torch.nn.Sequential(*L)
        self.out = torch.nn.Conv1d(h, 256 + 2, 1)

    def forward(self, mel):                       # (B,T,128) → (B,T,258)
        return self.out(self.net(mel.transpose(1, 2))).transpose(1, 2)


def aux_loss(head, mel, cont, f0c, pad):
    o = head(mel)
    m = (~pad).float()
    lc = (1 - torch.nn.functional.cosine_similarity(o[..., :256].float(), cont.float(), dim=-1))
    lc = (lc * m).sum() / m.sum()
    v = (f0c[..., 1] > 0).float() * m
    lp = ((o[..., 256].float() - f0c[..., 0].float()).abs() * v).sum() / v.sum().clamp(min=1)
    lv = torch.nn.functional.binary_cross_entropy_with_logits(o[..., 257].float(), (f0c[..., 1] > 0).float(), reduction="none")
    lv = (lv * m).sum() / m.sum()
    return lc, lp, lv


def flow_loss_xhat(model, x1, cont, f0c, loud, body, pad, band):
    """model.loss 와 같되 예측한 깨끗한 멜 x̂1 과 t 도 돌려준다"""
    from soma_flow.models.flow import SIGMA
    g = model.cond(body)
    B = x1.shape[0]
    t = torch.rand(B, device=x1.device)
    x0 = torch.randn_like(x1); tt = t[:, None, None]
    xt = (1 - (1 - SIGMA) * tt) * x0 + tt * x1
    u = x1 - (1 - SIGMA) * x0
    v = model(xt, t, cont, f0c, loud, g, pad)
    m = (~pad)[..., None].float()
    e = (v.float() - u.float()) ** 2
    bm = (torch.arange(NMEL, device=x1.device)[None, None] < band[:, None, None]).float()
    fm = (e * m * bm).sum() / (m * bm).sum()
    x1h = xt + (1 - tt) * v                      # 이 시점에서 모델이 그린 깨끗한 멜 추정
    return fm, x1h, t
CROP = 384


def speech_base():
    """지금 소마 목소리 세대의 (말하는 법 모델 기반 파일, 멜 flow 파일)"""
    from soma_flow.synthesis.checkpoints import p, base
    fp = p("flow2_latest.pt")
    fs = torch.load(fp, map_location="cpu", weights_only=False)
    return fs.get("base", base()), fp


def load_norms():
    b, fp = speech_base()
    s = torch.load(b, map_location="cpu", weights_only=False)
    return s, fp


def item(r, body, bnorm, crop=CROP, rnd=random):
    d = np.load(r["path"])
    m = d["mel"].astype(np.float32); f0 = apply_f0_override(r["path"], d["f0"].astype(np.float32)[:len(m)])
    n = len(m)
    c = cont_to_frames(d["cont"].astype(np.float32), n)
    st = rnd.randrange(0, max(1, n - crop + 1)) if crop else 0
    sl = slice(st, st + crop) if crop else slice(0, n)
    lf, vu = interp_lf0(f0)
    f0c = torch.stack([torch.from_numpy((lf - LF0_MU) / LF0_SD).float(), torch.from_numpy(vu * 2 - 1).float()], -1)
    bv = torch.from_numpy(np.asarray(body[r["spk"]], np.float32))
    return dict(mel=torch.from_numpy(m[sl]), cont=c[sl], f0c=f0c[sl], loud=loudness(m)[sl], body=bv, band=int(r["band"]), st=st,
                art=clip_art(r["path"]))


def clip_art(path):
    """노래 클립의 발성 기관 상수 (6,) = [z 5개, 있음 1]. 말하기 학습과 같은 추정기·정규화(artic.norm·clip_const). 없으면 전부 0."""
    try:
        from soma_flow.articulatory import features as AR
        st = AR._stats()
        a = AR.get(path) if st is not None else None
        if a is not None:
            z = AR.norm(a, st)
            if ((z[:, 9] > .5) & (z[:, 0] != 0)).sum() >= 5:
                c = np.clip(np.asarray(AR.clip_const(z), np.float32), -4, 4)
                if np.isfinite(c).all():
                    return torch.from_numpy(np.concatenate([c, [1.0]]).astype(np.float32))
    except Exception:
        pass
    return torch.zeros(6)


def art_batch(items, dev):
    return torch.stack([it.get("art", torch.zeros(6)) for it in items]).to(dev)


def collate(items, mnorm, bnorm, dev):
    T = max(len(x["mel"]) for x in items); B = len(items)
    x = torch.zeros(B, T, NMEL); c = torch.zeros(B, T, items[0]["cont"].shape[1]); f = torch.zeros(B, T, 2); l = torch.zeros(B, T, 1)
    pad = torch.ones(B, T, dtype=torch.bool)
    for i, it in enumerate(items):
        L = len(it["mel"])
        x[i, :L] = it["mel"]; c[i, :L] = it["cont"]; f[i, :L] = it["f0c"]; l[i, :L] = it["loud"]; pad[i, :L] = False
    x = ((x.to(dev) - mnorm[0]) / mnorm[1]).masked_fill(pad.to(dev)[..., None], 0)
    body = torch.stack([((it["body"].to(dev) - bnorm[0]) / bnorm[1]).clamp(-4, 4) for it in items])
    band = torch.tensor([it["band"] for it in items], device=dev)
    return x, c.to(dev), f.to(dev), l.to(dev), body, pad.to(dev), band


BODY_CFG = 1.0                                  # 커버가 정함(soma_flow.synthesis.cover --body-cfg)


@torch.no_grad()
def convert(model, it, mnorm, bnorm, soma_body, key=0., dev="cuda:0", steps=32, temp=0.3, art=None, solver="euler", sway=0.0):
    """한 구절을 소마 몸으로: 음높이는 key 반음 이동"""
    f0c = it["f0c"].clone()
    f0c[:, 0] = f0c[:, 0] + key * np.log(2) / 12 / LF0_SD
    x, c, f, l, _, pad, _ = collate([dict(it, f0c=f0c)], mnorm, bnorm, dev)
    b = ((torch.as_tensor(soma_body, device=dev, dtype=torch.float32) - bnorm[0]) / bnorm[1]).clamp(-4, 4)[None]                     # 학습 때와 같은 범위(예전 ±2.5 는 소마·귀엽게 설정을 잘라 냈다)
    if getattr(model, "art", None) is not None:      # art: 기관 상수 5개(z) — 없으면 '입력 없음'
        model._art = None if art is None else torch.cat([torch.as_tensor(art, dtype=torch.float32), torch.ones(1)]).to(dev)[None]
    try:
        y = model.sample(c, f, l, b, pad, steps=steps, temp=temp, cfg=BODY_CFG, solver=solver, sway=sway)
    finally:
        if getattr(model, "art", None) is not None:
            model._art = None
    return (y[0].float() * mnorm[1] + mnorm[0]).T


def auto_key(f0_hz, soma_lf_mean):
    """원곡 음높이를 소마 음역 가까이로: 옥타브(12반음) 단위로만 옮긴다(조성 유지)"""
    v = f0_hz[f0_hz > 1]
    if not len(v):
        return 0.
    st = 12 * (soma_lf_mean - np.log(np.median(v))) / np.log(2)
    return float(12 * np.round(st / 12))


def evaluate(model, val, mnorm, bnorm, step, dev, eval_dev):
    from soma_flow.evaluation.judge import judge
    from soma_flow.synthesis.infer import soma_body_raw
    from soma_flow.models.vocoder import vocode
    import pyworld as pw
    import torchaudio
    rb = soma_body_raw("cpu")
    model.eval()
    outs, srcs, cents = [], [], []
    for i, r in enumerate(val):
        it = item(r, val_body[0], bnorm, crop=0)
        f0 = np.load(r["path"])["f0"].astype(np.float32)
        k = auto_key(f0, float(rb[-2]))
        m = convert(model, it, mnorm, bnorm, rb, k, dev)
        w = vocode(m, dev); w = w / max(1e-4, np.abs(w).max()) * .9
        src = vocode(torch.from_numpy(np.load(r["path"])["mel"].astype(np.float32).T), dev)
        sf.write(os.path.join(SMP, f"{step:06d}_{i}_soma.wav"), w, 44100)
        if step == 0 or not os.path.exists(os.path.join(SMP, f"src_{i}.wav")):
            sf.write(os.path.join(SMP, f"src_{i}.wav"), src / max(1e-4, np.abs(src).max()) * .9, 44100)
        x = torchaudio.functional.resample(torch.from_numpy(w), 44100, 16000).numpy().astype(np.float64)
        fo, t = pw.dio(x, 16000, f0_floor=65, f0_ceil=1100, frame_period=512 / 44100 * 1000)
        fo = pw.stonemask(x, fo, t, 16000)
        L = min(len(fo), len(f0)); tg = f0[:L] * 2 ** (k / 12)
        ok = (fo[:L] > 1) & (tg > 1)
        if ok.sum() > 10:
            cents.append(float(np.median(np.abs(1200 * np.log2(fo[:L][ok] / tg[ok])))))
        outs.append(w); srcs.append(src)
    model.train()
    torch.cuda.empty_cache()
    hs = judge(srcs, ["가"] * len(srcs), eval_dev)["heard"]                 # 원곡 보컬 받아쓰기를 정답으로
    r2 = judge(outs, hs, eval_dev)
    rec = dict(step=step, cent=round(float(np.mean(cents)), 1) if cents else None, mos=round(float(np.mean(r2["mos"])), 3),
               lyric_cer=round(float(np.mean(r2["cer"])), 3), heard=list(zip(hs[:3], r2["heard"][:3])), t=time.strftime("%H:%M:%S"))
    open(EVAL, "a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("[점검]", rec, flush=True)


val_body = [None]


def main():
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--eval-dev", default="cuda:1")
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--tag", default="")
    ap.add_argument("--lam", type=float, default=0.5, help="그린 멜의 가사·음정 보존 손실 세기")
    a = ap.parse_args()
    DATA = a.data
    dev = torch.device(a.dev)
    os.makedirs(CK, exist_ok=True); os.makedirs(SMP, exist_ok=True)
    rows = clean_rows([json.loads(l) for l in open(os.path.join(DATA, "manifest.jsonl"), encoding="utf-8")])
    body = json.load(open(os.path.join(DATA, "body_vectors.json")))
    rows = [r for r in rows if r["spk"] in body and r["nf"] >= 80 and r["src"] not in DROP_SRC
            and not any(x in r["id"] for x in DROP_ID)]
    lt = os.path.join(DATA, "lyric_test.json")              # 가사 시험 곡(GTSinger 한국어 10%)은 학습에서 뺀다
    if os.path.exists(lt):
        held = {x["id"] for x in json.load(open(lt, encoding="utf-8"))}
        rows = [r for r in rows if r["id"] not in held]
    spk = sorted({r["spk"] for r in rows})
    val_spk = set(spk[1::23])                            # 몇 명은 학습에서 빼고 검증(처음 듣는 가수)
    tr = [r for r in rows if r["spk"] not in val_spk]
    val = [r for r in rows if r["spk"] in val_spk and 300 < r["nf"] < 900][:6] or rows[:4]
    val_body[0] = body
    by = {}
    for r in tr:
        by.setdefault(r["src"], []).append(r)
    names = list(by); w = np.array([WEIGHTS.get(k, 1.) for k in names]); w = w / w.sum()
    # 가수 음높이로 가중: 평소 음높이 140 Hz → 0.25배, 240 Hz 이상 → 1.5배 (소마는 높은 목소리)
    rw = {k: np.cumsum(np.array([float(np.clip((np.exp(body[r["spk"]][-2]) - 140) / 100 * 1.25 + .25, .25, 1.5)) for r in v])
                       * np.array(hi_weights(v))) for k, v in by.items()}      # 여성 가수 우선 × 고음 구절 우선
    print("원천별 구절:", {k: len(v) for k, v in by.items()}, "· 검증 가수", sorted(val_spk), flush=True)
    s, fp = load_norms()
    mnorm = tuple(t.to(dev) for t in s["mnorm"]); bnorm = tuple(t.to(dev) for t in s["bnorm"])
    model = SingVC().to(dev)
    print("파라미터", round(sum(p.numel() for p in model.parameters()) / 1e6, 1), "M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), a.lr, betas=(.9, .99), weight_decay=1e-2)
    lp = os.path.join(CK, f"singvc{a.tag}_latest.pt")
    step = 0
    if os.path.exists(lp):
        st = torch.load(lp, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step = st["step"]
        print("이어서:", step, flush=True)
    else:
        fl = torch.load(fp, map_location="cpu", weights_only=False)["P"]
        mel_sd = {k[4:]: v for k, v in fl.items() if k.startswith("mel.")}
        took = model.warm_start(mel_sd, s["M"])
        print("이어받은 층:", took, "←", os.path.basename(fp), flush=True)
    head = AuxHead().to(dev)
    hp = os.path.join(CK, f"singaux{a.tag}_latest.pt")
    if os.path.exists(hp):
        head.load_state_dict(torch.load(hp, map_location=dev)["head"])
    opt.add_param_group(dict(params=head.parameters()))
    bf16 = torch.cuda.get_device_capability(dev)[0] >= 8
    rnd = random.Random(step)
    lr = lambda k: a.lr * min(1.0, k / 2000) * max(.1, 1 - k / a.steps)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(6)

    def draw():
        b = []
        for _ in range(a.batch):
            src = names[int(np.searchsorted(np.cumsum(w), rnd.random()))]
            cw = rw[src]
            b.append(by[src][int(np.searchsorted(cw, rnd.random() * cw[-1]))])
        return b

    nxt = pool.submit(lambda: [item(r, body, bnorm) for r in draw()])
    logf = open(LOG, "a", encoding="utf-8"); t0 = time.time(); acc, nacc, best = 0., 0, 9e9
    if step == 0:
        try:
            evaluate(model, val, mnorm, bnorm, 0, dev, a.eval_dev)
        except Exception as e:
            print("[점검 실패]", repr(e), flush=True)
    model.train()
    aux_acc = [0, 0, 0]
    while step < a.steps:
        items = nxt.result(); nxt = pool.submit(lambda: [item(r, body, bnorm) for r in draw()])
        x, c, f, l, bv, pad, band = collate(items, mnorm, bnorm, dev)
        for g in opt.param_groups:
            g["lr"] = lr(step + 1)
        with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
            fm, x1h, tt = flow_loss_xhat(model, x, c, f, l, bv, pad, band)
            rc, rp, rv = aux_loss(head, x, c, f, pad)                 # 머리를 실제 멜로 학습
            for p_ in head.parameters():
                p_.requires_grad_(False)
            gc_, gp, gv = aux_loss(head, x1h, c, f, pad)               # 그린 멜이 가사·음정을 지키는지(머리는 고정)
            for p_ in head.parameters():
                p_.requires_grad_(True)
            wt = float((tt ** 2).mean())
            loss = fm + rc + rp + rv + a.lam * wt * (gc_ + 2 * gp + gv)
        if not torch.isfinite(loss):
            continue
        opt.zero_grad(set_to_none=True); loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)):
            continue
        opt.step(); step += 1; acc += fm.item(); nacc += 1
        aux_acc = [x_ + y_.item() for x_, y_ in zip(aux_acc, (gc_, gp, rc))]
        if step % 100 == 0:
            rec = dict(step=step, fm=round(acc / nacc, 4), lr=round(lr(step), 7), sps=round(100 / (time.time() - t0), 2), t=time.strftime("%H:%M:%S"),
                       gen_cont=round(aux_acc[0] / 100, 4), gen_pitch=round(aux_acc[1] / 100, 4), real_cont=round(aux_acc[2] / 100, 4))
            aux_acc = [0, 0, 0]
            acc, nacc, t0 = 0., 0, time.time()
            logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
            if step > 3000 and rec["fm"] > best * 1.4 + .05 and os.path.exists(lp):      # 붕괴 감지
                st = torch.load(lp, map_location=dev, weights_only=False)
                model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step = st["step"]; a.lr *= .5
                print(f"[붕괴 감지] 되돌림 → {step}단계, 학습률 {a.lr}", flush=True); continue
            best = min(best, rec["fm"])
        if step % 2000 == 0:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, base=speech_base()[0], flow=fp), lp + ".tmp")
            os.replace(lp + ".tmp", lp)
            torch.save(dict(head=head.state_dict()), hp)
        if step % 5000 == 0:
            try:
                evaluate(model, val, mnorm, bnorm, step, dev, a.eval_dev)
            except Exception as e:
                print("[점검 실패]", repr(e), flush=True)
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, base=speech_base()[0], flow=fp), lp)
    print("완료", step, flush=True)


if __name__ == "__main__":
    main()
