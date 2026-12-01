"""말하는 법 모델 구어 추가 학습: base_v3(200,000단계) → base_v4. 꺼져도 다시 실행하면 이어서.
사용: python -m soma_flow.training.legacy_train_kspon [--dev cuda:0] [--steps 30000] [--frames 6000]

  - 배치를 번갈아 낸다: 기존 스튜디오 데이터(014·133, 전 대역) 1 : KsponSpeech 자유 대화 1.
    기존 데이터를 계속 섞어야 구어를 배우는 동안 원래 발음·음색 실력을 잊지 않는다.
  - KsponSpeech 는 16kHz 녹음이라 8kHz 위가 비어 있다 → 정렬·멜 손실을 아래 HI_BIN 대역에서만 계산하고,
    세기(멜 전체 평균) 손실은 계산하지 않는다(정답이 왜곡돼 있으므로). 음높이·길이·정렬은 그대로 배운다.
  - 정규화 값(mnorm·bnorm)은 base_v3 것을 그대로 쓴다 → 그 위의 flow·보코더와 단위가 어긋나지 않는다.
결과: ckpt/base_v4.pt (flow 디코더 v4 가 이것을 고정 기반으로 쓴다)"""
import argparse
import os
from soma_flow.paths import workdir
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from soma_flow.text.korean import to_ids
from soma_flow.data.audio_spec import COLLOQ_DIR as KS, HI_BIN
from soma_flow.models.acoustic import NMEL, Speaker2, mas
from soma_flow.training.legacy_train_v2 import CK, ROOT, batches, collate, load_rows, prefetch

HERE = workdir("speech")
LOG = os.path.join(HERE, "kspon_log.jsonl")
SRC_BASE = os.path.join(CK, "base_v3.pt")
OUT_BASE = os.path.join(CK, "base_v4.pt")
LP = os.path.join(CK, "kspon_latest.pt")


def step_loss(M, ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style, K=NMEL):
    g = M.cond(bv, emo, inten, style)
    h, pad = M.encode(ids, pos, g)
    mu = M.prior(h).float()[..., :K]
    xf = x.float()
    xk = xf[..., :K]
    logp = -0.5 * ((xk ** 2).sum(-1)[:, None, :] - 2 * torch.einsum("bnd,btd->bnt", mu, xk) + (mu ** 2).sum(-1)[..., None]) / K
    valid = (~pad)[..., None] & (~fpad)[:, None, :]
    logp = logp.masked_fill(~valid, -1e4)
    with torch.no_grad():
        path = mas(logp, nx, ny)
    l_align = -(logp * path).sum() / ny.sum()
    dur = path.sum(2).long()
    ld = M.dur(h.detach() + g[:, None].detach(), pad)[..., 0].float()
    l_dur = F.mse_loss(ld[~pad], torch.log1p(dur.float())[~pad])
    d = dur.float().clamp(min=1)
    pt = torch.einsum("bnt,bt->bn", path, pz) / d
    if K == NMEL:
        et = torch.einsum("bnt,bt->bn", path, xf.mean(-1)) / d
        hv, pp, ep = M.variance(h, pad, g, pt, et)
        l_var = F.mse_loss(pp.float()[~pad], pt[~pad]) + F.mse_loss(ep.float()[~pad], et[~pad])
    else:                                                   # 세기 정답이 없음 → 예측 세기로 진행, 음높이만 학습
        hv, pp, ep = M.variance(h, pad, g, pt, None)
        l_var = F.mse_loss(pp.float()[~pad], pt[~pad])
    xe, pad2, inp = M.expand(hv, dur)
    y1, y2 = M.decode(xe, pad2, inp, g)
    L = min(y1.shape[1], xf.shape[1])
    m = (~fpad[:, :L])[..., None].float()
    den = m.sum() * K
    l_rec = (((y1[:, :L, :K].float() - xk[:, :L]).abs() * m).sum() + ((y2[:, :L, :K].float() - xk[:, :L]).abs() * m).sum()) / den
    total = l_align + l_dur + l_var + 2 * l_rec
    return total, dict(align=l_align.item(), dur=l_dur.item(), var=l_var.item(), rec=l_rec.item())


def kspon_rows():
    rows = []
    for l in open(os.path.join(KS, "manifest.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        try:
            r["ids"], r["pos"] = to_ids(r["text"])
        except Exception:
            continue
        if len(r["ids"]) + 2 < r["nf"] < 900 and r["nf"] / len(r["ids"]) < 25:
            rows.append(r)
    return rows


def main():
    global KS, OUT_BASE, LP
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--frames", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--ks", default=KS, help="KsponSpeech 전처리 폴더")
    ap.add_argument("--out-base", default=OUT_BASE)
    ap.add_argument("--lp", default=LP)
    ap.add_argument("--fp32", action="store_true", help="bf16 을 못 쓰는 GPU(GTX 16xx)에서 시험할 때")
    a = ap.parse_args()
    KS, OUT_BASE, LP = a.ks, a.out_base, a.lp
    dev = torch.device(a.dev)
    src = torch.load(SRC_BASE, map_location=dev, weights_only=False)
    mnorm = tuple(t.to(dev) for t in src["mnorm"]); bnorm = tuple(t.to(dev) for t in src["bnorm"])
    M = Speaker2().to(dev); M.load_state_dict(src["M"])
    from soma_flow.text.korean import ID
    with torch.no_grad():                                     # 새 웃음 기호는 '하' 소리(ㅎ+ㅏ)에서 출발 — 처음부터 웃음 비슷하게
        if src["M"]["emb.weight"].shape[0] <= ID["<laugh>"]:
            M.emb.weight[ID["<laugh>"]] = (M.emb.weight[ID["Oㅎ"]] + M.emb.weight[ID["Va"]]) / 2
    opt = torch.optim.AdamW(M.parameters(), a.lr, betas=(.9, .98), weight_decay=1e-2)
    step = 0
    if os.path.exists(LP):
        s = torch.load(LP, map_location=dev, weights_only=False)
        M.load_state_dict(s["M"]); opt.load_state_dict(s["opt"]); step = s["step"]
        print("이어서:", step, flush=True)
    body = {k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(ROOT, "body_vectors.json"))).items()}
    kb = {k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(KS, "body_vectors.json"))).items()}
    body.update(kb)
    spk = sorted(k for k in body if not k.startswith("kspon/"))
    val = set(spk[3::45])
    tr = [r for r in load_rows() if r["spk"] in body and r["spk"] not in val]
    ks = [r for r in kspon_rows() if r["spk"] in body]
    print(f"스튜디오 {len(tr)}문장 + 자유 대화 {len(ks)}문장 · 기반 {src['step']}단계 · 8kHz 아래 {HI_BIN}대역만", flush=True)
    lr = lambda s: a.lr * min(1.0, s / 1000) * max(.2, 1 - s / a.steps)
    logf = open(LOG, "a", encoding="utf-8"); t0 = time.time(); acc = {"s": {}, "k": {}}; best = {"s": 9e9, "k": 9e9}

    def stream():
        while True:
            A, B = batches(tr, a.frames), batches(ks, a.frames)
            for x, y in zip(A, B):
                yield "s", x
                yield "k", y

    def prep(item):
        kind, b = item
        return kind, collate(b, mnorm, body, bnorm, dev)

    M.train()
    for kind, batch in prefetch(stream(), prep, depth=4, workers=3):
        if step >= a.steps:
            break
        for gr in opt.param_groups:
            gr["lr"] = lr(step + 1)
        with torch.autocast("cuda", torch.bfloat16, enabled=not a.fp32):
            loss, parts = step_loss(M, *batch, K=NMEL if kind == "s" else HI_BIN)
        if not torch.isfinite(loss):
            continue
        opt.zero_grad(set_to_none=True); loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)):
            continue
        opt.step(); step += 1
        for k, v in parts.items():
            acc[kind][k] = acc[kind].get(k, 0) + v
        if step % 200 == 0:
            rec = dict(step=step, lr=round(lr(step), 7), sps=round(200 / (time.time() - t0), 2), t=time.strftime("%H:%M:%S"))
            for kk in ("s", "k"):
                rec.update({f"{kk}_{n}": round(v / 100, 4) for n, v in acc[kk].items()})
            acc = {"s": {}, "k": {}}; t0 = time.time()
            logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
            # 붕괴 감지: 스튜디오 데이터 재현 손실이 크게 튀면 마지막 저장으로 되돌리고 학습률 절반
            if step > 2000 and rec.get("s_rec", 0) > best["s"] * 1.3 + .05 and os.path.exists(LP):
                s = torch.load(LP, map_location=dev, weights_only=False)
                M.load_state_dict(s["M"]); opt.load_state_dict(s["opt"]); step = s["step"]; a.lr *= .5
                print(f"[붕괴 감지] 되돌림 → {step}단계, 학습률 {a.lr}", flush=True)
                continue
            best["s"] = min(best["s"], rec.get("s_rec", 9e9))
        if step % 2000 == 0:
            torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=step), LP + ".tmp"); os.replace(LP + ".tmp", LP)
    torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=step), LP)
    torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=src["step"] + step, mnorm=src["mnorm"], bnorm=src["bnorm"],
                    kspon_steps=step, from_base=SRC_BASE), OUT_BASE)
    print(f"완료: {OUT_BASE} (기반 {src['step']} + 구어 {step}단계)", flush=True)


if __name__ == "__main__":
    main()
