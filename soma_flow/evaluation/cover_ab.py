"""같은 곡의 커버 여러 개 비교: 가사(원곡 보컬 받아쓰기 대비 CER) · 음정 오차(센트) · 음질(UTMOS, 8초 창) · 원곡/소마 닮음.
사용: python -m soma_flow.evaluation.cover_ab <커버폴더> [<커버폴더> ...] [--dev cuda:0]"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _cer(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


def load16(p):
    y, sr = sf.read(p, dtype="float32", always_2d=True)
    return torchaudio.functional.resample(torch.from_numpy(y.mean(1)), sr, 16000).numpy()


def windows(o, L=8 * 16000):
    rms = [float(np.sqrt((o[s:s + L] ** 2).mean())) for s in range(0, len(o) - L, L)]
    thr = 0.25 * max(rms)
    return [s for k, s in enumerate(range(0, len(o) - L, L)) if rms[k] > thr]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--lang", default=None, help="받아쓰기 언어(기본 자동)")
    a = ap.parse_args()
    from soma_flow.synthesis.pitch_rmvpe import f0_16k
    import whisper
    W = whisper.load_model("large-v3-turbo" if hasattr(whisper, "available_models") and "large-v3-turbo" in whisper.available_models() else "medium", device=a.dev)
    mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(a.dev).eval()
    L = 8 * 16000
    o = load16(os.path.join(a.dirs[0], "stems_hq", "vocals_dry.wav"))
    st = windows(o)
    tr = lambda x: W.transcribe(x, language=a.lang, fp16=False, condition_on_previous_text=False)["text"].strip()
    ref = [tr(o[s:s + L]) for s in st]
    fo = [f0_16k(o[s:s + L], a.dev)[0] for s in st]
    res = {}
    for d in a.dirs:
        c = load16(os.path.join(d, "soma_vocal.wav"))
        hyp = [tr(c[s:s + L]) for s in st]
        keep = [i for i, r in enumerate(ref) if len(r.replace(" ", "")) >= 4]
        cer = float(np.mean([_cer(ref[i].replace(" ", ""), hyp[i].replace(" ", "")) for i in keep])) if keep else None
        cents = []
        for s, f1 in zip(st, fo):
            f2 = f0_16k(c[s:s + L], a.dev)[0]
            n = min(len(f1), len(f2)); v = (f1[:n] > 50) & (f2[:n] > 50)
            if v.sum() > 20:
                cents.append(float(np.median(np.abs(1200 * np.log2(f2[:n][v] / f1[:n][v])))))
        with torch.inference_mode():
            ms = [float(mos(torch.from_numpy(c[s:s + L])[None].to(a.dev), 16000)) for s in st]
        fl = {}
        fp = os.path.join(d, "flip_check.json")
        if os.path.exists(fp):
            fl = list(json.load(open(fp, encoding="utf-8")).values())[0]
        res[os.path.basename(d)] = dict(lyric_cer=round(cer, 3) if cer is not None else None, pitch_cent=round(float(np.median(cents)), 1),
                                        utmos=round(float(np.mean(ms)), 3), sim_orig=fl.get("mean_orig"), sim_soma=fl.get("mean_soma"),
                                        flips=fl.get("flips"), sample=list(zip(ref[:3], hyp[:3])))
        print(os.path.basename(d), {k: v for k, v in res[os.path.basename(d)].items() if k != "sample"}, flush=True)
    out = os.path.join(os.path.dirname(a.dirs[0]), "ab_result.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("저장:", out)


if __name__ == "__main__":
    main()

