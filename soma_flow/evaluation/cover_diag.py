"""여러 커버 진단: (1) 보컬이 끊기거나 갑자기 작아지는 구간 (2) 곡끼리 화자 닮음 (3) 곡 안에서 원곡 가수가 바뀔 때 소마도 따라 바뀌는지.
사용: python -m soma_flow.evaluation.cover_diag [--dev cuda:1] [--dirs 커버폴더 ...]   (기본: sing/covers/yt_*)"""
import argparse
import os
from soma_flow.paths import workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import glob
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import os
HERE = workdir("singing")
def load(p, sr=16000):
    y, s = sf.read(p, dtype="float32", always_2d=True)
    return torchaudio.functional.resample(torch.from_numpy(y.mean(1)), s, sr).numpy()


def db(x):
    return 20 * np.log10(np.sqrt((x ** 2).mean() + 1e-10))


def gaps(o, c, hop=0.5):
    """원곡 보컬이 소리 나는데 소마가 12dB 넘게 작거나(작아짐) 30dB 넘게 작은(안 나옴) 0.5초 구간"""
    H = int(hop * 16000)
    n = min(len(o), len(c)) // H
    do = np.array([db(o[i * H:(i + 1) * H]) for i in range(n)])
    dc = np.array([db(c[i * H:(i + 1) * H]) for i in range(n)])
    loud = do > do.max() - 30
    rel = (dc - do)[loud]
    med = float(np.median(rel)) if loud.any() else 0
    d = dc - do - med
    miss = loud & (d < -30); quiet = loud & (d < -12) & ~miss

    def spans(m):
        out, i = [], 0
        while i < n:
            if m[i]:
                j = i
                while j < n and m[j]:
                    j += 1
                out.append([round(i * hop, 1), round(j * hop, 1)]); i = j
            else:
                i += 1
        return out
    return dict(voiced_s=round(float(loud.sum() * hop), 1), missing_s=round(float(miss.sum() * hop), 1),
                quiet_s=round(float(quiet.sum() * hop), 1), missing=spans(miss)[:20], quiet=spans(quiet)[:20])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--dirs", nargs="*")
    ap.add_argument("--win", type=float, default=4.0)
    a = ap.parse_args()
    dirs = a.dirs or sorted(glob.glob(os.path.join(HERE, "covers", "yt_*")))
    dev = torch.device(a.dev)
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    ec = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": str(dev)},
                                        savedir=os.path.join(SOMA_DATA_ROOT, r"v6_mel\stream\_ecapa"), local_strategy=LocalStrategy.COPY)

    def emb(w):
        with torch.inference_mode():
            e = ec.encode_batch(torch.from_numpy(np.asarray(w, np.float32))[None].to(dev)).squeeze()
        return torch.nn.functional.normalize(e.float(), dim=0).cpu().numpy()

    def mean(es):
        c = np.mean(es, 0); return c / np.linalg.norm(c)

    L = int(a.win * 16000)
    songs = {}
    for d in dirs:
        name = os.path.basename(d).split("_v6c")[0].replace("yt_", "")
        o = load(os.path.join(d, "stems_hq", "vocals_dry.wav")); c = load(os.path.join(d, "soma_vocal.wav"))
        g = gaps(o, c)
        n = min(len(o), len(c))
        rm = [np.sqrt((o[s:s + L] ** 2).mean()) for s in range(0, n - L, L)]
        thr = 0.15 * max(rm)
        st = [s for k, s in enumerate(range(0, n - L, L)) if rm[k] > thr and np.sqrt((c[s:s + L] ** 2).mean()) > thr * 0.2]
        O = np.stack([emb(o[s:s + L]) for s in st]); C = np.stack([emb(c[s:s + L]) for s in st])
        # 곡 안: 원곡 창끼리 닮음 패턴 ↔ 소마 창끼리 닮음 패턴 상관(1에 가까우면 원곡 가수가 바뀔 때 소마도 따라 바뀜)
        iu = np.triu_indices(len(st), 1)
        so, sc = (O @ O.T)[iu], (C @ C.T)[iu]
        follow = float(np.corrcoef(so, sc)[0, 1]) if len(so) > 3 else None
        songs[name] = dict(O=O, C=C, gaps=g, follow=round(follow, 3) if follow is not None else None,
                           soma_within=round(float(sc.mean()), 3), orig_within=round(float(so.mean()), 3), windows=len(st))
        print(name, g["missing_s"], g["quiet_s"], follow, flush=True)
    names = list(songs)
    co = {k: mean(v["O"]) for k, v in songs.items()}; cc = {k: mean(v["C"]) for k, v in songs.items()}
    rr = {f"{x}~{y}": round(float(cc[x] @ cc[y]), 3) for i, x in enumerate(names) for y in names[i + 1:]}
    oo = {f"{x}~{y}": round(float(co[x] @ co[y]), 3) for i, x in enumerate(names) for y in names[i + 1:]}
    ro = {x: dict(own_orig=round(float(cc[x] @ co[x]), 3),
                  other_orig=round(float(np.mean([cc[x] @ co[y] for y in names if y != x])), 3),
                  other_soma=round(float(np.mean([cc[x] @ cc[y] for y in names if y != x])), 3)) for x in names}
    res = dict(per_song={k: {kk: vv for kk, vv in v.items() if kk not in ("O", "C")} for k, v in songs.items()},
               soma_vs_soma=rr, orig_vs_orig=oo, soma_vs_orig=ro,
               mean_soma_soma=round(float(np.mean(list(rr.values()))), 3), mean_orig_orig=round(float(np.mean(list(oo.values()))), 3))
    out = os.path.join(HERE, "covers", "cover_diag.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
