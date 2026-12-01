"""Flow matching 디코더 학습 (꺼져도 다시 실행하면 이어서).
사용: python -m soma_flow.training.legacy_train_flow_v2 [--dev cuda:0] [--eval-dev cuda:1] [--frames 6000] [--steps 150000]

Speaker2 는 base_for_flow.pt 로 고정(얼림)한다. 학습되는 것은 FlowDecoder 뿐이다.
5000단계마다 검증 화자 + 소마(k1.22_f340_anime) 문장을 '회귀 디코더' 와 'flow 디코더' 로 각각 소리 내
UTMOS·Whisper 로 채점해 flow_eval_log.jsonl 에 남긴다(좋아지는지 숫자로 비교)."""
import argparse
import os
from soma_flow.paths import workdir
import json
import os
import random
import shutil
import time

import numpy as np
import soundfile as sf
import torch

from soma_flow.models.flow import FlowDecoder, base_teacher
from soma_flow.models.acoustic import Speaker2
from soma_flow.training.legacy_train_v2 import CK, ROOT, SMP, batches, collate, load_rows

HERE = workdir("speech")
LOG, EVAL = os.path.join(HERE, "flow_log.jsonl"), os.path.join(HERE, "flow_eval_log.jsonl")
from soma_flow.synthesis.checkpoints import base as _base
BASE = _base()
LINES = [("안녕하세요, 저는 소마예요.", 0, 0), ("오늘 날씨가 정말 좋네요!", 1, 2), ("이름이 뭐예요?", 0, 0),
         ("그건 너무 슬픈 이야기야.", 2, 2), ("왜 내 말을 안 들어!", 3, 2)]


def evaluate(M, Fd, mnorm, bnorm, val_body, dev, eval_dev, step, first=False):
    from soma_flow.evaluation.judge import judge
    from soma_flow.synthesis.infer import soma_body_raw, synth_with
    Fd.eval()
    out = dict(step=step, t=time.strftime("%H:%M:%S"))
    kinds = [("flow", Fd)] + ([("base", None)] if first else [])
    for kind, fd in kinds:
        for who, braw, style in (("val", val_body, 2), ("soma", soma_body_raw(), 1)):
            waves, texts = [], []
            for i, (t, e, it) in enumerate(LINES):
                w = synth_with(M, mnorm, bnorm, t, e, it, style, eval_dev, body_raw=braw, flow=fd)
                sf.write(os.path.join(SMP, f"flow{step:07d}_{kind}_{who}{i}.wav"), w, 44100)
                waves.append(w); texts.append(t)
            torch.cuda.empty_cache()
            r = judge(waves, texts, eval_dev)
            out[f"{kind}_{who}_mos"] = round(float(np.mean(r["mos"])), 3)
            out[f"{kind}_{who}_cer"] = round(float(np.mean(r["cer"])), 3)
            if kind == "flow":
                out[f"{who}_heard"] = r["heard"][:3]
    Fd.train()
    open(EVAL, "a", encoding="utf-8").write(json.dumps(out, ensure_ascii=False) + "\n")
    print("[점검]", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--eval-dev", default="cuda:1")
    ap.add_argument("--frames", type=int, default=6000)
    ap.add_argument("--steps", type=int, default=150000)
    a = ap.parse_args()
    dev = torch.device(a.dev)
    os.makedirs(SMP, exist_ok=True)
    if not os.path.exists(BASE):
        shutil.copy(os.path.join(CK, "latest.pt"), BASE)
    bs = torch.load(BASE, map_location=dev)
    M = Speaker2().to(dev).eval(); M.load_state_dict(bs["M"])
    for p in M.parameters():
        p.requires_grad_(False)
    mnorm = tuple(t.to(dev) for t in bs["mnorm"]); bnorm = tuple(t.to(dev) for t in bs["bnorm"])
    print(f"말하는 법 모델 고정: {bs['step']}단계", flush=True)
    rows = load_rows()
    body = {k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(ROOT, "body_vectors.json"))).items()}
    rows = [r for r in rows if r["spk"] in body]
    spk = sorted(body); val = set(spk[3::45])
    tr = [r for r in rows if r["spk"] not in val]
    val_body = body[sorted(val)[0]]
    Fd = FlowDecoder().to(dev)
    print("flow 디코더 파라미터", round(sum(p.numel() for p in Fd.parameters()) / 1e6, 1), "M", flush=True)
    opt = torch.optim.AdamW(Fd.parameters(), 1e-4, betas=(.9, .99), weight_decay=1e-2)
    step, lp, good = 0, os.path.join(CK, "flow_latest.pt"), os.path.join(CK, "flow_good.pt")
    lr_scale = [1.0]
    if os.path.exists(lp):
        s = torch.load(lp, map_location=dev)
        Fd.load_state_dict(s["F"]); opt.load_state_dict(s["opt"]); step = s["step"]; lr_scale[0] = s.get("lr_scale", 1.0)
        print("이어서:", step, flush=True)
    lr = lambda s: 1e-4 * lr_scale[0] * min(s / 2000, (2000 / max(s, 1)) ** .5)
    logf = open(LOG, "a", encoding="utf-8"); t0 = time.time(); acc = 0.; nbad = 0; best = 9e9
    first = step == 0
    while step < a.steps:
        for b in batches(tr, a.frames):
            ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style = collate(b, mnorm, body, bnorm, dev)
            with torch.autocast("cuda", torch.bfloat16):
                mu, h, g = base_teacher(M, ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style)
                loss = Fd.loss(x.float(), mu, h, g, fpad)
            if not torch.isfinite(loss):
                nbad += 1; continue
            for gr in opt.param_groups:
                gr["lr"] = lr(step + 1)
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(Fd.parameters(), 1.0)
            if not torch.isfinite(gn):
                nbad += 1; continue
            opt.step(); step += 1; acc += loss.item()
            if step % 100 == 0:
                rec = dict(step=step, fm=round(acc / 100, 4), lr=round(lr(step), 7), skipped=nbad,
                           sps=round(100 / (time.time() - t0), 2), t=time.strftime("%H:%M:%S"))
                acc = 0.; t0 = time.time(); logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
                if step > 3000 and rec["fm"] > best * 1.4 + .05 and os.path.exists(good):
                    s = torch.load(good, map_location=dev); Fd.load_state_dict(s["F"]); opt.load_state_dict(s["opt"]); step = s["step"]
                    lr_scale[0] *= .5
                    print(f"[붕괴 감지] {rec['fm']} > 최저 {best:.3f} → {step}단계로 되돌림, 학습률 x{lr_scale[0]}", flush=True)
                    continue
                best = min(best, rec["fm"])
                if step % 1000 == 0 and rec["fm"] < best * 1.1:
                    torch.save(dict(F=Fd.state_dict(), opt=opt.state_dict(), step=step, lr_scale=lr_scale[0]), good)
            if step % 2000 == 0:
                torch.save(dict(F=Fd.state_dict(), opt=opt.state_dict(), step=step, lr_scale=lr_scale[0], base=BASE), lp + ".tmp")
                os.replace(lp + ".tmp", lp)
            if step % 5000 == 0:
                try:
                    evaluate(M, Fd, mnorm, bnorm, val_body, dev, a.eval_dev, step, first)
                    first = False
                except Exception as e:
                    print("[점검 실패]", repr(e), flush=True)
            if step >= a.steps:
                break


if __name__ == "__main__":
    main()
