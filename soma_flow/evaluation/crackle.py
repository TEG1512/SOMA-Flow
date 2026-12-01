"""지지직임 원인 분해.
지표(말소리 구간만)
  burst : 4~12kHz 대역 크기가 앞뒤 프레임 중앙값보다 6dB 넘게 튀는 프레임 수 / 초  (짧게 툭툭 튀는 고역 = 지지직)
  rough : 멜 상위 대역(약 5kHz~)의 프레임 간 크기 변화 평균(dB)                     (고역이 매 프레임 들쭉날쭉)
  floor : 배음 사이 바닥 잡음 — 2~8kHz 에서 하위 20% 빈의 크기 - 상위 5% 빈의 크기(dB, 낮을수록 깨끗)
비교: 사람 녹음 / 사람 멜→BigVGAN / GPT-SoVITS / 소마(온도·단계·고역 평활 여러 설정)
사용: python -m soma_flow.evaluation.crackle [--dev cuda:0]"""
import argparse
import os
from soma_flow.paths import workdir
import glob
import json
import os

import numpy as np
import soundfile as sf
import torch

HERE = workdir("speech")
OUT = os.path.join(HERE, "lab", "crackle")
LINES = ["어? 잠깐만, 이거 뭐야? 진짜 대박인데~", "아니 근데 이건 좀 아니지 않아?", "오늘은 같이 게임 해 볼 건데요, 음, 뭐부터 할까?",
         "와, 채팅 고마워~ 다들 밥은 먹었어?", "헐, 방금 그거 봤어? 나 완전 놀랐잖아!", "그니까, 내 말이 그 말이야. 그치~"]


def metrics(w, sr=44100):
    import scipy.signal as ss
    w = np.asarray(w, np.float64)
    f, t, S = ss.stft(w, sr, nperseg=1024, noverlap=768)
    P = np.abs(S) ** 2 + 1e-14
    tot = 10 * np.log10(P.sum(0))
    sp = tot > tot.max() - 35
    hb = (f >= 4000) & (f <= 12000)
    E = 10 * np.log10(P[hb].sum(0))
    med = np.array([np.median(E[max(0, i - 4):i + 5]) for i in range(len(E))])
    burst = float(((E - med) > 6)[sp].sum() / max(1e-3, sp.sum() * 256 / sr))
    mb = (f >= 5000) & (f <= 16000)
    Ed = 10 * np.log10(P[mb])
    rough = float(np.mean(np.abs(np.diff(Ed, axis=1))[:, sp[1:]])) if sp.sum() > 2 else 0.
    band = (f >= 2000) & (f <= 8000)
    B = 10 * np.log10(P[band][:, sp])
    floor = float(np.mean(np.percentile(B, 20, axis=0) - np.percentile(B, 95, axis=0))) if sp.any() else 0.
    return dict(burst=round(burst, 1), rough=round(rough, 2), floor=round(floor, 1))


def avg(rs):
    return {k: round(float(np.mean([r[k] for r in rs])), 2) for k in rs[0]}


def smooth_hi(m, start=80, k=3):
    """멜(128,F) 상위 대역만 시간 방향으로 k 프레임 평활(로그 영역)"""
    x = m.clone()
    ker = torch.ones(1, 1, k, device=m.device) / k
    hi = torch.nn.functional.conv1d(torch.nn.functional.pad(x[start:][:, None], (k // 2, k // 2), mode="replicate"), ker)[:, 0]
    w = torch.linspace(0, 1, x.shape[0] - start, device=m.device)[:, None]       # 위로 갈수록 더 평활
    x[start:] = x[start:] * (1 - w) + hi * w
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    from soma_flow.evaluation.quality import human
    from soma_flow.models.vocoder import mel as to_mel, vocode
    from soma_flow.synthesis.infer import Voice, _cond_tensors, soma_body_raw, CLAMP
    from soma_flow.models.flow_mel import base_infer2
    import torchaudio
    res = {}
    H = human(12)
    res["사람_녹음"] = avg([metrics(y, sr) for y, sr in H])
    hv = []
    for i, (y, sr) in enumerate(H):
        y44 = torchaudio.functional.resample(torch.from_numpy(y), sr, 44100) if sr != 44100 else torch.from_numpy(y)
        os.environ["LUNA_VOCODER_FT"] = "0"
        w = vocode(to_mel(y44[None].to(a.dev))[0], a.dev)
        if i < 3:
            sf.write(os.path.join(OUT, f"human_bigvgan_{i}.wav"), w, 44100)
        hv.append(metrics(w))
    res["사람멜_BigVGAN"] = avg(hv)
    g = sorted(glob.glob(os.path.join(HERE, "bench", "gsv*.wav")))
    res["GPT-SoVITS"] = avg([metrics(*sf.read(p)) for p in g])
    print(json.dumps(res, ensure_ascii=False), flush=True)

    v = Voice(a.dev)
    braw = soma_body_raw(a.dev)
    b = ((torch.as_tensor(braw, device=a.dev) - v.bnorm[0].to(a.dev)) / v.bnorm[1].to(a.dev)).clamp(-CLAMP, CLAMP)[None]
    mels = {}
    configs = {"T0.667_N16": (0.667, 16), "T0.5_N16": (0.5, 16), "T0.35_N16": (0.35, 16), "T0.35_N32": (0.35, 32), "T0.2_N32": (0.2, 32)}
    for name, (temp, nfe) in configs.items():
        mels[name] = []
        for i, t in enumerate(LINES):
            torch.manual_seed(i)
            ids, pos, e, it, st, stch = _cond_tensors(t, 0, 1, "anime", a.dev)
            with torch.inference_mode():
                mu, h, gg, pad, kind, inp = base_infer2(v.M, ids, pos, b, e, it, st, dur_flow=v.dur_flow, stretch=stch, dur_temp=.6)
                y, _ = v.flow.sample(mu, h, gg, pad, kind, inp, nfe, temp, pitch_temp=.8, pitch_range=1.6)
            mels[name].append((y[0].float() * v.mnorm[1].to(a.dev) + v.mnorm[0].to(a.dev)).T)
    for vf in ("0", "1"):
        os.environ["LUNA_VOCODER_FT"] = vf
        import soma_flow.models.vocoder as VV
        VV._m.clear()
        tag = "원래보코더" if vf == "0" else "추가학습보코더"
        variants = [(n, lambda m: m) for n in configs] + [("T0.35_N32+고역평활", None)]
        for name, fn in variants:
            src = mels["T0.35_N32" if fn is None else name]
            rs = []
            for i, m in enumerate(src):
                mm = smooth_hi(m) if fn is None else m
                w = vocode(mm, a.dev)
                sf.write(os.path.join(OUT, f"{tag}_{name}_{i}.wav"), w / max(1e-4, np.abs(w).max()) * .9, 44100)
                rs.append(metrics(w))
            res[f"소마_{tag}_{name}"] = avg(rs)
            print(f"소마_{tag}_{name}", res[f"소마_{tag}_{name}"], flush=True)
    json.dump(res, open(os.path.join(OUT, "crackle.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
