"""배음 선명도(멜 주파수 방향 봉우리·골짜기 깊이) 진단 + 선명화 후처리 시험.
사용: python -m soma_flow.data.lab_sharp [--dev cuda:0] [--eval-dev cuda:1]"""
import argparse
import os
from soma_flow.paths import workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import random
import re

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import os

from soma_flow.data.audio_spec import SPEECH_DIR as ROOT
HERE = workdir("speech")
OUT = os.path.join(HERE, "lab", "sharp")
LINES = ["어? 잠깐만, 이거 뭐야? 진짜 대박인데~", "아니 근데 이건 좀 아니지 않아?", "오늘은 같이 게임 해 볼 건데요, 음, 뭐부터 할까?",
         "와, 채팅 고마워~ 다들 밥은 먹었어?", "헐, 방금 그거 봤어? 나 완전 놀랐잖아!", "그니까, 내 말이 그 말이야. 그치~"]
BANDS = [(0, 30), (30, 60), (60, 90), (90, 128)]


def resid(m, k=7):
    """m: (128,F) 로그 멜 → 주파수 방향으로 k 빈 평활한 것과의 차(배음 봉우리·골짜기)"""
    x = m[None] if m.dim() == 2 else m
    s = F.avg_pool1d(F.pad(x.transpose(1, 2).reshape(-1, 1, x.shape[1]), (k // 2, k // 2), mode="replicate"), k, 1)
    s = s.reshape(x.shape[0], x.shape[2], x.shape[1]).transpose(1, 2)
    return (x - s)[0] if m.dim() == 2 else x - s


def contrast(m, voiced):
    r = resid(m)[:, voiced]
    return [float(r[a:b].std()) if r.shape[1] else 0. for a, b in BANDS]


def sharpen(m, voiced, gain):
    """유성 프레임에서만 대역별로 배음 봉우리·골짜기를 gain 배로(gain = [대역4개])"""
    r = resid(m)
    g = torch.ones(128, device=m.device)
    for (a, b), x in zip(BANDS, gain):
        g[a:b] = x
    g = F.avg_pool1d(F.pad(g[None, None], (4, 4), mode="replicate"), 9, 1)[0, 0]
    vm = torch.as_tensor(voiced, device=m.device, dtype=m.dtype)
    vm = F.avg_pool1d(F.pad(vm[None, None], (1, 1), mode="replicate"), 3, 1)[0, 0]          # 경계 부드럽게
    return m + r * (g[:, None] - 1) * vm[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--eval-dev", default="cuda:1")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.environ["LUNA_VOCODER_FT"] = "0"
    from soma_flow.synthesis.infer import Voice, _cond_tensors, soma_body_raw, CLAMP
    from soma_flow.models.flow_mel import base_infer2
    from soma_flow.models.vocoder import vocode
    from soma_flow.evaluation.judge import judge
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "manifest.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if r["spk"].startswith("133") and r["style"] == 1]
    random.Random(2).shuffle(rows)
    hc = []
    for r in rows[:200]:
        d = np.load(r["path"])
        m = torch.from_numpy(d["mel"].astype(np.float32).T)
        v = d["f0"].astype(np.float32)[:m.shape[1]] > 1
        if v.sum() > 20:
            hc.append(contrast(m, v))
    human = np.mean(hc, 0)
    print("사람 배음 선명도(대역 0-30/30-60/60-90/90-128):", np.round(human, 3), flush=True)

    v = Voice(a.dev)
    braw = soma_body_raw(a.dev)
    b = ((torch.as_tensor(braw, device=a.dev) - v.bnorm[0].to(a.dev)) / v.bnorm[1].to(a.dev)).clamp(-CLAMP, CLAMP)[None]
    items = []
    for s in range(2):
        for i, t in enumerate(LINES):
            torch.manual_seed(i * 7 + s)
            ids, pos, e, it, st, stch = _cond_tensors(t, 0, 1, "anime", a.dev)
            with torch.inference_mode():
                mu, h, g, pad, kind, inp = base_infer2(v.M, ids, pos, b, e, it, st, dur_flow=v.dur_flow, stretch=stch, dur_temp=.6)
                y, f0 = v.flow.sample(mu, h, g, pad, kind, inp, 16, .667, pitch_temp=.8, pitch_range=1.6)
            m = (y[0].float() * v.mnorm[1].to(a.dev) + v.mnorm[0].to(a.dev)).T
            items.append((t, m, (f0[0] > 1).cpu().numpy()))
    soma = np.mean([contrast(m.cpu(), vv) for _, m, vv in items], 0)
    ratio = np.clip(human / np.maximum(soma, 1e-3), 1, 4)
    print("소마 배음 선명도:", np.round(soma, 3), " 사람/소마:", np.round(ratio, 2), flush=True)

    variants = {"원본": [1, 1, 1, 1], "사람수준": list(ratio), "절반만큼": list(1 + (ratio - 1) * .5), "1.5배과장": list(1 + (ratio - 1) * 1.5)}
    res = dict(human_contrast=list(np.round(human, 3)), soma_contrast=list(np.round(soma, 3)))
    clean = [re.sub(r"[~]", "", t) for t, _, _ in items]
    for name, gain in variants.items():
        ws = []
        for k, (t, m, vv) in enumerate(items):
            mm = sharpen(m, vv, gain)
            w = vocode(mm, a.dev)
            w = w / max(1e-4, np.abs(w).max()) * .9
            sf.write(os.path.join(OUT, f"{name}_{k}.wav"), w, 44100); ws.append(w)
        torch.cuda.empty_cache()
        r = judge(ws, clean, a.eval_dev)
        from soma_flow.evaluation.crackle import metrics, avg
        res[name] = dict(gain=[round(x, 2) for x in gain], mos=round(float(np.mean(r["mos"])), 3), cer=round(float(np.mean(r["cer"])), 3),
                         **avg([metrics(w) for w in ws]), heard=r["heard"][:2])
        print(name, {k: x for k, x in res[name].items() if k != "heard"}, flush=True)
    json.dump(res, open(os.path.join(OUT, "sharp.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
