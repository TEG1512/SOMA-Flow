"""학습 데이터 음높이 보정: 고음 구절(p90>450Hz)·옥타브 튐이 있는 구절만 RMVPE + 옥타브 보정으로 다시 잰다.
원본 npz 는 건드리지 않고 보정값을 따로 둔다 → soma_flow.training.singing_data.item 이 있으면 그것을 쓴다(LUNA_SING_F0R=0 이면 끔).
소리: npz 안 원 녹음(wav)이 있으면 그것, 없으면 NVIDIA BigVGAN 으로 멜을 소리 낸 것.
출력: $SOMA_DATA_ROOT/sing_f0r/<경로 해시>.npy (float16, 멜 프레임 수) + report.json
사용: python -m soma_flow.data.singing_f0_fix [--dev cuda:1] [--p90 450] [--limit 0]   (꺼져도 다시 실행하면 이어서)"""
import argparse
import os
from soma_flow.paths import SOMA_DATA_ROOT, SOMA_EXT_ROOT
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import os
OUT = os.environ.get("LUNA_SING_F0R_DIR", os.path.join(SOMA_DATA_ROOT, r"sing_v5_f0r"))
SR = 44100
_DONE = None


def key(path):
    return hashlib.md5(path.encode("utf-8")).hexdigest()[:20]


def override(path):
    global _DONE
    if _DONE is None:
        _DONE = {f[:-4] for f in os.listdir(OUT) if f.endswith(".npy")} if os.path.isdir(OUT) else set()
    k = key(path)
    if k not in _DONE:
        return None
    try:
        return np.load(os.path.join(OUT, k + ".npy")).astype(np.float32)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--p90", type=float, default=450)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jumps", type=int, default=3, help="옥타브 튐이 이 수 이상인 구절도 대상")
    ap.add_argument("--batch", type=int, default=6)
    a = ap.parse_args()
    import torchaudio
    from soma_flow.data.singing_hi_index import DATA, load
    from soma_flow.training.singing_data import clean_rows
    from soma_flow.synthesis.pitch_rmvpe import f0_mel
    os.makedirs(OUT, exist_ok=True)
    ix = load()
    if not ix:
        sys.exit("먼저 python -m soma_flow.data.singing_hi_index")
    c = ix["clips"]
    rows = clean_rows([json.loads(l) for l in open(os.path.join(DATA, "manifest.jsonl"), encoding="utf-8")])
    speech = ("vctk", "speech_ko", "speech_zh", "speech_ja")
    tgt = [r for r in rows if r["src"] not in speech and r["id"] in c and (c[r["id"]][1] > a.p90 or c[r["id"]][5] >= a.jumps)]
    tgt.sort(key=lambda r: -c[r["id"]][1])                          # 높은 구절부터
    done = {f[:-4] for f in os.listdir(OUT) if f.endswith(".npy")}
    todo = [r for r in tgt if key(r["path"]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"대상 {len(tgt)}구절 · 이미 {len(tgt) - len([r for r in tgt if key(r['path']) not in done])} · 이번 {len(todo)}", flush=True)
    dev = torch.device(a.dev)
    from soma_flow.models.vocoder import BV_DIR, NAME
    sys.path.insert(0, BV_DIR)
    import bigvgan
    G = bigvgan.BigVGAN.from_pretrained(NAME, use_cuda_kernel=False); G.remove_weight_norm(); G = G.eval().to(dev)
    rs = torchaudio.transforms.Resample(SR, 16000).to(dev)
    stat = dict(n=0, changed_frames=0.0, octave_fixed=0, voiced_before=0, voiced_after=0)
    t0 = time.time()
    for i, r in enumerate(todo):
        try:
            d = np.load(r["path"])
            m = d["mel"].astype(np.float32); f_old = d["f0"].astype(np.float32)[:len(m)]
            with torch.inference_mode():
                if "wav" in d.files:
                    w = torch.from_numpy(d["wav"].astype(np.float32) / 32767).to(dev)
                else:
                    w = G(torch.from_numpy(m.T)[None].to(dev))[0, 0].float()
                y16 = rs(w[None])[0].cpu().numpy()
            f_new, how = f0_mel(y16, len(m), dev=a.dev)
        except Exception as e:
            print("  실패", r["id"], repr(e), flush=True); continue
        both = (f_old > 50) & (f_new > 50)
        if both.any():
            dc = np.abs(12 * np.log2(f_new[both] / f_old[both]))
            stat["changed_frames"] += float((dc > 1).mean()); stat["octave_fixed"] += int((dc > 9).sum())
        stat["voiced_before"] += int((f_old > 50).sum()); stat["voiced_after"] += int((f_new > 50).sum()); stat["n"] += 1
        np.save(os.path.join(OUT, key(r["path"]) + ".npy"), f_new.astype(np.float16))
        if i % 500 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(todo)} · {how} · 구절당 {el / (i + 1) * 1000:.0f}ms · 1반음 넘게 바뀐 프레임 평균 "
                  f"{stat['changed_frames'] / max(1, stat['n']):.1%} · 옥타브 교정 {stat['octave_fixed']}프레임", flush=True)
    rep = dict(stat, changed_frames=round(stat["changed_frames"] / max(1, stat["n"]), 4), t=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("완료:", rep, flush=True)


if __name__ == "__main__":
    main()
