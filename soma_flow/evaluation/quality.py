"""지직임 진단: 유성 구간의 배음 사이 잡음(비주기성)과 순간 충격음(클릭)을 사람·GPT-SoVITS·소마 여러 설정에서 같은 방식으로 잰다.
사용: python -m soma_flow.evaluation.quality   → tts2/lab/ 에 wav + quality.json"""
import glob
import os
from soma_flow.paths import workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import io
import json
import os
import random
import zipfile

import numpy as np
import soundfile as sf
import torch
import os

HERE = workdir("speech")
OUT = os.path.join(HERE, "lab")
R133 = os.environ.get("SOMA_EVAL_RAW_DIR", os.path.join(SOMA_DATA_ROOT, "eval_raw"))
LINES = ["어? 잠깐만, 이거 뭐야? 진짜 대박인데~", "아니 근데 이건 좀 아니지 않아?", "오늘은 같이 게임 해 볼 건데요, 음… 뭐부터 할까?",
         "와, 채팅 고마워~ 다들 밥은 먹었어?", "헐, 방금 그거 봤어? 나 완전 놀랐잖아!", "그니까, 내 말이 그 말이야. 그치~"]


def quality(w, sr=44100):
    """→ ap: 2~8kHz 평균 비주기성(dB, 낮을수록 배음이 깨끗) · click: 유성 구간 1초당 충격음 수"""
    import pyworld as pw
    x = np.asarray(w, np.float64)
    if sr != 44100:
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, 44100).numpy()
    f0, t = pw.dio(x, 44100, f0_floor=80, f0_ceil=1000, frame_period=5)
    f0 = pw.stonemask(x, f0, t, 44100)
    ap = pw.d4c(x, f0, t, 44100)
    fr = np.fft.rfftfreq((ap.shape[1] - 1) * 2, 1 / 44100)
    band = (fr >= 2000) & (fr <= 8000)
    v = f0 > 1
    apv = float(np.mean(20 * np.log10(ap[v][:, band] + 1e-6))) if v.sum() > 10 else 0.
    d2 = np.abs(np.diff(x, 2))
    n = 220
    k = len(d2) // n
    loc = np.sqrt(np.mean(x[:k * n].reshape(k, n) ** 2, 1)) + 1e-6
    vm = np.repeat(np.interp(np.arange(k) * n / 44100, t, v.astype(float)) > .5, n)
    click = int(np.sum((d2[:k * n] > 1.2 * np.repeat(loc, n)) & vm))
    return dict(ap=round(apv, 2), click=round(click / max(1e-3, vm.sum() / 44100), 1))


def human(n=12):
    zs = sorted(glob.glob(os.path.join(R133, "TS_애니체_*.zip")))
    rnd = random.Random(3)
    out = []
    for zp in rnd.sample(zs, min(n, len(zs))):
        z = zipfile.ZipFile(zp)
        names = [x for x in z.namelist() if x.endswith(".wav")]
        y, sr = sf.read(io.BytesIO(z.read(rnd.choice(names))), dtype="float32")
        out.append((y if y.ndim == 1 else y.mean(1), sr))
    return out


def avg(rs):
    return {k: round(float(np.mean([r[k] for r in rs])), 2) for k in rs[0]}


def main():
    os.makedirs(OUT, exist_ok=True)
    from soma_flow.synthesis.infer import Voice, synth_with
    from soma_flow.models.vocoder import mel, vocode
    res = {}
    H = human()
    res["사람_애니체"] = avg([quality(y, sr) for y, sr in H])
    import torchaudio
    rec = []
    for i, (y, sr) in enumerate(H):        # 사람 멜 → BigVGAN: 보코더가 낼 수 있는 한계
        y44 = torchaudio.functional.resample(torch.from_numpy(y), sr, 44100) if sr != 44100 else torch.from_numpy(y)
        w = vocode(mel(y44[None].cuda())[0], "cuda:0")
        sf.write(os.path.join(OUT, f"human_bigvgan_{i}.wav"), w, 44100); rec.append(quality(w))
    res["사람_BigVGAN재합성"] = avg(rec)
    res["GPT-SoVITS"] = avg([quality(*sf.read(p)) for p in sorted(glob.glob(os.path.join(HERE, "bench", "gsv*.wav")))])
    v = Voice("cuda:0")
    for name, kw in {"소마_기본(16단계,온도0.667)": {}, "소마_32단계": dict(nfe=32), "소마_온도0.5": dict(temp=0.5),
                     "소마_32단계_온도0.5": dict(nfe=32, temp=0.5), "소마_정리끔": dict(clean=False)}.items():
        rs = []
        for i, t in enumerate(LINES):
            torch.manual_seed(i)
            w = synth_with(v.M, v.mnorm, v.bnorm, t, 0, 1, "anime", "cuda:0", flow=v.flow, dur_flow=v.dur_flow,
                           dur_temp=.6, pitch_temp=.8, pitch_range=1.6, **kw)
            sf.write(os.path.join(OUT, f"{name}_{i}.wav"), w, 44100); rs.append(quality(w))
        res[name] = avg(rs)
        print(name, res[name], flush=True)
    json.dump(res, open(os.path.join(OUT, "quality.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
