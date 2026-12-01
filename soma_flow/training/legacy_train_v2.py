"""소마 말하는 법 v2 학습 (꺼져도 다시 실행하면 이어서).
사용: python -m soma_flow.training.legacy_train_v2 [--dev cuda:0] [--frames 6000] [--steps 200000]

v1 에서 계산이 깨진(NaN) 원인과 대책
  - fp16 넘침 + 최고 학습률 2e-3 → bf16 + 최고 5e-4(워밍업 4000단계 후 역제곱근 감소)
  - 손실이 유한하지 않으면 그 단계를 건너뛰고 기록, 30번 연속이면 마지막 정상 체크포인트로 되돌린다.
  - 정기 점검: 5000단계마다 검증 화자 문장을 BigVGAN 으로 소리 내고 UTMOS·Whisper 로 채점해 기록(숫자만 보고 속지 않도록)."""
import argparse
import os
from soma_flow.paths import CKPT_DIR, workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import random
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from soma_flow.text.korean import to_ids
from soma_flow.models.acoustic import NMEL, Speaker2, mas
import os

from soma_flow.data.audio_spec import SPEECH_DIR as ROOT
HERE = workdir("speech")
CK, SMP = CKPT_DIR, os.path.join(HERE, "samples")
LOG, EVAL = os.path.join(HERE, "train_log.jsonl"), os.path.join(HERE, "eval_log.jsonl")
EVAL_LINES = [("안녕하세요, 저는 소마예요.", 0, 0, 1), ("오늘 날씨가 정말 좋네요!", 1, 2, 1),
              ("이름이 뭐예요?", 0, 0, 1), ("그건 너무 슬픈 이야기야.", 2, 2, 1), ("왜 내 말을 안 들어!", 3, 2, 1)]


def load_rows():
    rows = []
    for l in open(os.path.join(ROOT, "manifest.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        try:
            r["ids"], r["pos"] = to_ids(r["text"])
        except Exception:
            continue
        if len(r["ids"]) + 2 < r["nf"] < 1400 and r["nf"] / len(r["ids"]) < 25:
            rows.append(r)
    return rows


def prefetch(it, fn, depth=4, workers=3):
    """배치 준비(파일 읽기·텐서 만들기)를 스레드에서 미리 해 둔다 → GPU 가 데이터를 기다리지 않게. 순서는 유지."""
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    ex = ThreadPoolExecutor(workers)
    q = deque()
    for b in it:
        q.append(ex.submit(fn, b))
        if len(q) >= depth:
            yield q.popleft().result()
    while q:
        yield q.popleft().result()
    ex.shutdown()


def batches(rows, max_frames):
    rows = sorted(rows, key=lambda r: r["nf"] + random.random() * 30)
    out, cur, mx = [], [], 0
    for r in rows:
        mx2 = max(mx, r["nf"])
        if cur and mx2 * (len(cur) + 1) > max_frames:
            out.append(cur); cur, mx2 = [], r["nf"]
        cur.append(r); mx = mx2
    if cur:
        out.append(cur)
    random.shuffle(out)
    return out


def interp_lf0(f0):
    v = f0 > 1
    lf = np.zeros_like(f0)
    if v.sum() >= 2:
        idx = np.arange(len(f0))
        lf = np.interp(idx, idx[v], np.log(f0[v]))
    elif v.any():
        lf[:] = np.log(f0[v]).mean()
    return lf.astype(np.float32), v.astype(np.float32)


def collate(b, mnorm, body, bnorm, dev):
    N = max(len(r["ids"]) for r in b)
    data = [np.load(r["path"]) for r in b]
    T = max(len(d["mel"]) for d in data)
    B = len(b)
    ids = torch.zeros(B, N, dtype=torch.long); pos = torch.zeros(B, N, 3)
    x = torch.zeros(B, T, NMEL); pz = torch.zeros(B, T); vu = torch.zeros(B, T)
    nx = torch.zeros(B, dtype=torch.long); ny = torch.zeros(B, dtype=torch.long)
    for i, (r, d) in enumerate(zip(b, data)):
        m = d["mel"].astype(np.float32); L = len(m)
        ids[i, :len(r["ids"])] = torch.tensor(r["ids"]); pos[i, :len(r["pos"])] = torch.tensor(r["pos"])
        x[i, :L] = torch.from_numpy(m); nx[i] = len(r["ids"]); ny[i] = L
        lf, v = interp_lf0(d["f0"].astype(np.float32)[:L])
        bv = body[r["spk"]]
        pz[i, :L] = torch.from_numpy((lf - bv[-2]) / max(bv[-1], 0.03)).clamp(-4, 4) * torch.from_numpy(np.ones_like(lf))
        vu[i, :L] = torch.from_numpy(v)
    x = (x.to(dev) - mnorm[0]) / mnorm[1]
    fpad = torch.arange(T, device=dev)[None] >= ny.to(dev)[:, None]
    x = x.masked_fill(fpad[..., None], 0)
    bv = torch.stack([((torch.tensor(body[r["spk"]], device=dev) - bnorm[0]) / bnorm[1]).clamp(-4, 4) for r in b])
    emo = torch.tensor([r["emo"] for r in b], device=dev)
    inten = torch.tensor([r["inten"] for r in b], device=dev)
    style = torch.tensor([r["style"] for r in b], device=dev)
    return (ids.to(dev), pos.to(dev), x, pz.to(dev), vu.to(dev), nx.to(dev), ny.to(dev), fpad, bv, emo, inten, style)


def step_loss(M, ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style):
    g = M.cond(bv, emo, inten, style)
    h, pad = M.encode(ids, pos, g)
    mu = M.prior(h).float()
    xf = x.float()
    logp = -0.5 * ((xf ** 2).sum(-1)[:, None, :] - 2 * torch.einsum("bnd,btd->bnt", mu, xf) + (mu ** 2).sum(-1)[..., None]) / NMEL
    valid = (~pad)[..., None] & (~fpad)[:, None, :]
    logp = logp.masked_fill(~valid, -1e4)
    with torch.no_grad():
        path = mas(logp, nx, ny)
    l_align = -(logp * path).sum() / ny.sum()
    dur = path.sum(2).long()
    ld = M.dur(h.detach() + g[:, None].detach(), pad)[..., 0].float()
    l_dur = F.mse_loss(ld[~pad], torch.log1p(dur.float())[~pad])
    d = dur.float().clamp(min=1)
    vw = torch.einsum("bnt,bt->bn", path, vu)
    pt = torch.einsum("bnt,bt->bn", path, pz) / d                     # 음소별 억양(화자 기준 z)
    et = torch.einsum("bnt,bt->bn", path, xf.mean(-1)) / d            # 음소별 세기
    hv, pp, ep = M.variance(h, pad, g, pt, et)
    l_var = F.mse_loss(pp.float()[~pad], pt[~pad]) + F.mse_loss(ep.float()[~pad], et[~pad])
    del vw
    xe, pad2, inp = M.expand(hv, dur)
    y1, y2 = M.decode(xe, pad2, inp, g)
    L = min(y1.shape[1], xf.shape[1])
    m = (~fpad[:, :L])[..., None].float()
    den = m.sum() * NMEL
    l_rec = ((y1[:, :L].float() - xf[:, :L]).abs() * m).sum() / den + ((y2[:, :L].float() - xf[:, :L]).abs() * m).sum() / den
    total = l_align + l_dur + l_var + 2 * l_rec
    return total, dict(align=l_align.item(), dur=l_dur.item(), var=l_var.item(), rec=l_rec.item())


def evaluate(M, mnorm, bnorm, val_body, dev, step):
    """검증 화자 몸 + 소마 몸으로 말하게 하고 귀 모델로 채점한다."""
    from soma_flow.synthesis.infer import synth_with
    from soma_flow.evaluation.judge import judge
    M.eval()
    res = []
    for who, bvec in (("val", val_body), ("soma", None)):
        waves, texts = [], []
        for i, (t, e, it, st) in enumerate(EVAL_LINES):
            w = synth_with(M, mnorm, bnorm, t, e, it, st, dev, body_raw=bvec)
            sf.write(os.path.join(SMP, f"{step:07d}_{who}{i}.wav"), w, 44100)
            waves.append(w); texts.append(t)
        r = judge(waves, texts, dev)
        res.append(dict(who=who, mos=round(float(np.mean(r["mos"])), 3), cer=round(float(np.mean(r["cer"])), 3), heard=r["heard"]))
    M.train()
    rec = dict(step=step, t=time.strftime("%H:%M:%S"), **{f"{x['who']}_mos": x["mos"] for x in res},
               **{f"{x['who']}_cer": x["cer"] for x in res}, heard=res[0]["heard"][:3] + res[1]["heard"][:3])
    open(EVAL, "a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("[점검]", rec, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--eval-dev", default="cuda:1")
    ap.add_argument("--frames", type=int, default=6000)
    ap.add_argument("--steps", type=int, default=200000)
    a = ap.parse_args()
    os.makedirs(CK, exist_ok=True); os.makedirs(SMP, exist_ok=True)
    dev = torch.device(a.dev)
    rows = load_rows()
    body = {k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(ROOT, "body_vectors.json"))).items()}
    rows = [r for r in rows if r["spk"] in body]
    spk = sorted(body)
    val = set(spk[3::45])
    tr = [r for r in rows if r["spk"] not in val]
    print(f"학습 {len(tr)}문장 · 화자 {len(spk) - len(val)}명 · 검증 화자 {sorted(val)}", flush=True)
    val_body = next(body[s] for s in sorted(val) if s.startswith("014/TS22") or s.startswith("133/")) if val else None
    M = Speaker2().to(dev)
    print("파라미터", sum(p.numel() for p in M.parameters()) / 1e6, "M", flush=True)
    opt = torch.optim.AdamW(M.parameters(), 5e-4, betas=(.9, .98), weight_decay=1e-2)
    step = 0
    lr_scale = [1.0]
    lp = os.path.join(CK, "latest.pt")
    if os.path.exists(lp):
        s = torch.load(lp, map_location=dev)
        M.load_state_dict(s["M"]); opt.load_state_dict(s["opt"]); step = s["step"]
        mnorm = tuple(t.to(dev) for t in s["mnorm"]); bnorm = tuple(t.to(dev) for t in s["bnorm"])
        lr_scale[0] = s.get("lr_scale", 1.0)
        print("이어서:", step, flush=True)
    else:
        sm = np.concatenate([np.load(r["path"])["mel"].astype(np.float32) for r in random.sample(tr, 1000)])
        mnorm = (torch.tensor(sm.mean(0), device=dev), torch.tensor(sm.std(0), device=dev).clamp(min=1e-3))
        Bm = np.stack([body[k] for k in spk])
        bnorm = (torch.tensor(Bm.mean(0), device=dev), torch.tensor(Bm.std(0), device=dev).clamp(min=1e-4))
    lr = lambda s: 2e-4 * lr_scale[0] * min(s / 4000, (4000 / max(s, 1)) ** .5)
    logf = open(LOG, "a", encoding="utf-8"); t0 = time.time(); acc = {}; bad = 0; nbad = 0
    best_rec, good = 9e9, os.path.join(CK, "good.pt")
    while step < a.steps:
        for batch in prefetch(batches(tr, a.frames), lambda b: collate(b, mnorm, body, bnorm, dev)):
            for gr in opt.param_groups:
                gr["lr"] = lr(step + 1)
            with torch.autocast("cuda", torch.bfloat16):
                loss, parts = step_loss(M, *batch)
            if not torch.isfinite(loss):
                bad += 1; nbad += 1
                if bad >= 30 and os.path.exists(lp):
                    s = torch.load(lp, map_location=dev); M.load_state_dict(s["M"]); opt.load_state_dict(s["opt"]); step = s["step"]
                    print("[되돌림] 연속 비정상 → 마지막 체크포인트", step, flush=True); bad = 0
                continue
            bad = 0
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
            if not torch.isfinite(gn):
                nbad += 1; continue
            opt.step(); step += 1
            for k, v in parts.items():
                acc[k] = acc.get(k, 0) + v
            if step % 100 == 0:
                rec = {k: round(v / 100, 4) for k, v in acc.items()}; acc = {}
                rec.update(step=step, lr=round(lr(step), 6), skipped=nbad, sps=round(100 / (time.time() - t0), 2), t=time.strftime("%H:%M:%S"))
                t0 = time.time(); logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
                # 붕괴 감지: 재현 손실이 최저치보다 크게 튀면 마지막 정상 체크포인트로 되돌리고 학습률을 절반으로
                if step > 3000 and rec["rec"] > best_rec * 1.35 + .05 and os.path.exists(good):
                    s = torch.load(good, map_location=dev); M.load_state_dict(s["M"]); opt.load_state_dict(s["opt"]); step = s["step"]
                    lr_scale[0] *= .5
                    print(f"[붕괴 감지] rec {rec['rec']} > 최저 {best_rec:.3f} → {step}단계로 되돌림, 학습률 x{lr_scale[0]}", flush=True)
                    continue
                best_rec = min(best_rec, rec["rec"])
                if rec["rec"] < best_rec * 1.1 and step % 1000 == 0:
                    torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=step, mnorm=mnorm, bnorm=bnorm, lr_scale=lr_scale[0]), good)
            if step % 2000 == 0:
                torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=step, mnorm=mnorm, bnorm=bnorm, lr_scale=lr_scale[0]), lp + ".tmp")
                os.replace(lp + ".tmp", lp)
            if step % 5000 == 0:
                try:
                    evaluate(M, mnorm, bnorm, val_body, a.eval_dev, step)
                except Exception as e:
                    print("[점검 실패]", repr(e), flush=True)
                if step % 25000 == 0:
                    torch.save(dict(M=M.state_dict(), step=step, mnorm=mnorm, bnorm=bnorm), os.path.join(CK, f"M_{step:07d}.pt"))
            if step >= a.steps:
                break


if __name__ == "__main__":
    main()
