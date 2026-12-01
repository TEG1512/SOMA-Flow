"""말하는 법 모델 v5: base_v4 → base_v5. 다국어(한·일·영) + 감정 7종. 꺼져도 다시 실행하면 이어서.
사용: python -m soma_flow.training.legacy_train_v5 [--dev cuda:0] [--steps 60000]

배치를 원천별로 번갈아 낸다(비율 = WEIGHTS). 원천마다 녹음이 담은 대역(band) 아래에서만 정렬·멜 손실을 계산한다.
  studio   014·133 스튜디오(전 대역)          — 원래 한국어 실력·음색을 잊지 않게
  kspon    KsponSpeech 구어(8kHz 아래)        — v4 에서 배운 구어 발음 유지
  emotion  감정 자유대화 7감정(8kHz 아래)     — 놀람·두려움·애교를 '학습된 감정'으로
  en       Hi-Fi TTS 영어(전 대역)
  ja       JSUT(전 대역) + JVS(12kHz 아래)
정규화 값(mnorm·bnorm)은 base_v4 것 그대로 → 그 위의 flow·보코더와 단위가 맞는다. 결과에 emo7=True, langs 를 기록한다."""
import argparse
import os
from soma_flow.paths import workdir
import json
import os
import random
import time

import numpy as np
import torch

from soma_flow.text.korean import to_ids
from soma_flow.data.audio_spec import COLLOQ_DIR as KS, HI_BIN, MULTI_DIR as V5
from soma_flow.models.acoustic import NMEL, Speaker2
from soma_flow.training.legacy_train_v2 import CK, ROOT, batches, collate, load_rows, prefetch
from soma_flow.training.legacy_train_kspon import kspon_rows, step_loss

HERE = workdir("speech")
LOG = os.path.join(HERE, "v5_log.jsonl")
SRC_BASE, OUT_BASE, LP = os.path.join(CK, "base_v4.pt"), os.path.join(CK, "base_v5.pt"), os.path.join(CK, "v5_latest.pt")
WEIGHTS = dict(studio=3.0, kspon=1.0, emotion=1.5, en=1.5, ja=1.5)


def v5_rows():
    out = {}
    mp = os.path.join(V5, "manifest.jsonl")
    if not os.path.exists(mp):
        return out
    dp = os.path.join(V5, "emotion_drop.json")              # (이전 버전 모듈 emo_filter): 받아쓰기와 20% 넘게 다른 감정 클립
    drop = set(json.load(open(dp, encoding="utf-8"))["drop"]) if os.path.exists(dp) else set()
    for l in open(mp, encoding="utf-8"):
        r = json.loads(l)
        if r["id"] in drop:
            continue
        try:
            r["ids"], r["pos"] = to_ids(r["text"])
        except Exception:
            continue
        if len(r["ids"]) + 2 < r["nf"] < 1100 and r["nf"] / len(r["ids"]) < 25:
            g = "emotion" if r["src"] == "ko_emotion" else r["lang"] if r["lang"] in ("en", "ja") else None
            if g:
                out.setdefault(g, []).append(r)
    return out


def main():
    global V5, SRC_BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--frames", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--lp", default=LP)
    ap.add_argument("--out-base", default=OUT_BASE)
    ap.add_argument("--src-base", default=SRC_BASE)
    ap.add_argument("--v5", default=V5, help="multi_prep 결과 폴더")
    a = ap.parse_args()
    V5, SRC_BASE = a.v5, a.src_base
    dev = torch.device(a.dev)
    src = torch.load(SRC_BASE, map_location=dev, weights_only=False)
    mnorm = tuple(t.to(dev) for t in src["mnorm"]); bnorm = tuple(t.to(dev) for t in src["bnorm"])
    M = Speaker2().to(dev); M.load_state_dict(src["M"])
    opt = torch.optim.AdamW(M.parameters(), a.lr, betas=(.9, .98), weight_decay=1e-2)
    step = 0
    if os.path.exists(a.lp):
        s = torch.load(a.lp, map_location=dev, weights_only=False)
        M.load_state_dict(s["M"]); opt.load_state_dict(s["opt"]); step = s["step"]
        print("이어서:", step, flush=True)
    body = {k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(ROOT, "body_vectors.json"))).items()}
    for d in (KS, V5):
        bp = os.path.join(d, "body_vectors.json")
        if os.path.exists(bp):
            body.update({k: np.array(v, np.float32) for k, v in json.load(open(bp)).items()})
    spk = sorted(k for k in body if k.startswith("014/") or k.startswith("133/"))
    val = set(spk[3::45])
    groups = dict(studio=[r for r in load_rows() if r["spk"] in body and r["spk"] not in val],
                  kspon=[r for r in kspon_rows() if r["spk"] in body] if os.path.exists(os.path.join(KS, "manifest.jsonl")) else [])
    for k, v in v5_rows().items():
        groups[k] = [r for r in v if r["spk"] in body]
    groups = {k: v for k, v in groups.items() if len(v) >= int(os.environ.get("LUNA_V5_MIN", "50"))}
    print("원천별 문장:", {k: len(v) for k, v in groups.items()}, "· 기반", src["step"], "단계", flush=True)
    names = list(groups); w = np.array([WEIGHTS.get(k, 1.) for k in names]); w = w / w.sum()
    lr = lambda s: a.lr * min(1.0, s / 2000) * max(.15, 1 - s / a.steps)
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
        K = min(int(r.get("band", NMEL if k == "studio" else HI_BIN)) for r in b)
        return k, K, collate(b, mnorm, body, bnorm, dev)

    logf = open(LOG, "a", encoding="utf-8"); t0 = time.time(); acc = {}; best = 9e9
    M.train()
    for k, K, batch in prefetch(stream(), prep, depth=4, workers=3):
        if step >= a.steps:
            break
        for gr in opt.param_groups:
            gr["lr"] = lr(step + 1)
        with torch.autocast("cuda", torch.bfloat16, enabled=not a.fp32):
            loss, parts = step_loss(M, *batch, K=K)
        if not torch.isfinite(loss):
            continue
        opt.zero_grad(set_to_none=True); loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)):
            continue
        opt.step(); step += 1
        a_ = acc.setdefault(k, {"n": 0})
        a_["n"] += 1
        for n, v in parts.items():
            a_[n] = a_.get(n, 0) + v
        if step % 200 == 0:
            rec = dict(step=step, lr=round(lr(step), 7), sps=round(200 / (time.time() - t0), 2), t=time.strftime("%H:%M:%S"))
            for g, d in acc.items():
                rec.update({f"{g}_{n}": round(v / d["n"], 4) for n, v in d.items() if n != "n"})
            acc = {}; t0 = time.time()
            logf.write(json.dumps(rec, ensure_ascii=False) + "\n"); logf.flush(); print(rec, flush=True)
            sr = rec.get("studio_rec")
            if sr is not None:                    # 붕괴 감지: 스튜디오 재현 손실이 크게 튀면 마지막 저장으로
                if step > 3000 and sr > best * 1.3 + .05 and os.path.exists(a.lp):
                    s = torch.load(a.lp, map_location=dev, weights_only=False)
                    M.load_state_dict(s["M"]); opt.load_state_dict(s["opt"]); step = s["step"]; a.lr *= .5
                    print(f"[붕괴 감지] 되돌림 → {step}단계, 학습률 {a.lr}", flush=True)
                    continue
                best = min(best, sr)
        if step % 2000 == 0:
            torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=step), a.lp + ".tmp"); os.replace(a.lp + ".tmp", a.lp)
    torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=step), a.lp)
    torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=src["step"] + step, mnorm=src["mnorm"], bnorm=src["bnorm"],
                    v5_steps=step, from_base=SRC_BASE, emo7=True, langs=["ko", "ja", "en"]), a.out_base)
    print(f"완료: {a.out_base} (기반 {src['step']} + v5 {step}단계)", flush=True)


if __name__ == "__main__":
    main()
