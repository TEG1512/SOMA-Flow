"""커버 보컬이 구간별로 원곡 음색으로 뒤집히는지 2초 창으로 잰다(ECAPA).
소마 기준 = 다른 곡 소마 커버들 평균. 사용: python -m soma_flow.evaluation.cover_flip <커버 폴더> [<비교할 soma_vocal.wav> ...] [--dev cuda:1]"""
import argparse
import os
from soma_flow.paths import COVERS_DIR, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from soma_flow.evaluation.cover_diag import load
import os

C = os.path.join(COVERS_DIR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("vocals", nargs="*")
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--win", type=float, default=2.0)
    a = ap.parse_args()
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    ec = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": a.dev},
                                        savedir=os.path.join(SOMA_DATA_ROOT, r"v6_mel\stream\_ecapa"), local_strategy=LocalStrategy.COPY)

    def emb(w):
        with torch.inference_mode():
            e = ec.encode_batch(torch.from_numpy(np.asarray(w, np.float32))[None].to(a.dev)).squeeze()
        return torch.nn.functional.normalize(e.float(), dim=0).cpu().numpy()

    base = os.path.basename(a.dir.rstrip("\\/")).split("_v6c")[0]
    refs = []
    for p in glob.glob(os.path.join(C, "yt_*", "soma_vocal.wav")):
        if base in p:
            continue
        y = load(p); L = 4 * 16000
        for s in range(0, len(y) - L, L * 3):
            if np.sqrt((y[s:s + L] ** 2).mean()) > 0.02:
                refs.append(emb(y[s:s + L]))
    soma = np.mean(refs, 0); soma /= np.linalg.norm(soma)
    o = load(os.path.join(a.dir, "stems_hq", "vocals_dry.wav"))
    vs = a.vocals or [os.path.join(a.dir, "soma_vocal.wav")]
    W = int(a.win * 16000)
    res = {}
    for vp in vs:
        c = load(vp); n = min(len(o), len(c)); rows = []
        for s in range(0, n - W, W):
            if np.sqrt((o[s:s + W] ** 2).mean()) < 0.01 or np.sqrt((c[s:s + W] ** 2).mean()) < 0.005:
                continue
            eo, e = emb(o[s:s + W]), emb(c[s:s + W])
            rows.append(dict(t=s // 16000, orig=round(float(e @ eo), 3), soma=round(float(e @ soma), 3)))
        flips = [r for r in rows if r["orig"] > r["soma"]]
        res[vp] = dict(windows=len(rows), flips=len(flips), flip_at=[r["t"] for r in flips],
                       mean_orig=round(float(np.mean([r["orig"] for r in rows])), 3),
                       mean_soma=round(float(np.mean([r["soma"] for r in rows])), 3), rows=rows)
        print(f"{vp}\n  구간 {len(rows)} · 뒤집힘 {len(flips)} {res[vp]['flip_at']} · 원곡닮음 평균 {res[vp]['mean_orig']} · 소마닮음 평균 {res[vp]['mean_soma']}", flush=True)
    json.dump(res, open(os.path.join(a.dir, "flip_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


if __name__ == "__main__":
    main()
