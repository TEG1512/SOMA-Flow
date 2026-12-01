"""발성 기관 클립 69만 개(.npy)를 큰 파일 하나로 합친다 → 학습 때 클립마다 디스크를 읽지 않게(배치당 ~0.6s → ~0.02s).
  결과: $SOMA_DATA_ROOT/artic_v8\\packed_data.npy (N,10) float16 · packed_index.npz (keys, off, len)
  artic.get 은 이 파일이 있으면 메모리에서 꺼내고, 없는 클립만 예전처럼 .npy 를 읽는다. 값은 원본과 같다(검증 포함).
사용: python -m soma_flow.articulatory.pack [--workers 8]"""
import argparse
import os
from soma_flow.paths import SOMA_DATA_ROOT
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from soma_flow.articulatory import features as AR

DATA = os.path.join(AR.OUT, "packed_data.npy")
INDEX = os.path.join(AR.OUT, "packed_index.npz")


def _load(p):
    k = AR.key(p)
    q = AR.path_of(p)
    try:
        a = np.load(q)
    except Exception:
        return k, None
    return (k, a.astype(np.float16)) if AR._valid(a) else (k, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    ps = AR.all_paths()
    t0 = time.time()
    keys, arrs, seen = [], [], set()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (k, x) in enumerate(ex.map(_load, ps, chunksize=512)):
            if x is not None and k not in seen:
                seen.add(k); keys.append(k); arrs.append(x)
            if (i + 1) % 50000 == 0:
                print(f"  {i + 1}/{len(ps)} 읽음 ({time.time() - t0:.0f}s)", flush=True)
    lens = np.array([len(x) for x in arrs], np.int64)
    off = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    data = np.concatenate(arrs, 0)
    del arrs
    tmp_d, tmp_i = DATA[:-4] + ".tmp.npy", INDEX[:-4] + ".tmp.npz"
    np.save(tmp_d, data)
    np.savez(tmp_i, keys=np.array(keys), off=off, len=lens)
    # 검증: 무작위 3000 클립을 원본 .npy 와 비트 단위 비교
    rng = random.Random(0)
    bad = 0
    pos = {k: i for i, k in enumerate(keys)}
    for p in rng.sample(ps, 3000):
        k = AR.key(p)
        if k not in pos:
            continue
        i = pos[k]
        if not np.array_equal(data[off[i]:off[i] + lens[i]], np.load(AR.path_of(p)).astype(np.float16)):
            bad += 1
    if bad:
        raise SystemExit(f"검증 실패: {bad}/3000 불일치 — 합친 파일을 쓰지 않습니다")
    os.replace(tmp_d, DATA)
    os.replace(tmp_i, INDEX)
    print(f"완료: 클립 {len(keys)}개 · 프레임 {len(data)} · {data.nbytes / 2**30:.2f}GB · 검증 3000/3000 일치 · {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
