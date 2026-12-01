"""노래 구절마다 음높이 통계 색인 → 고음 구절 뽑힘 가중치·보코더 짝 고음 비율·음높이 보정 대상·커버 음역 판단에 쓴다.
출력: <DATA>/hi_index.json = {"clips": {id: [p50, p90, p99, 500Hz 위 비율, 600Hz 위 비율, 옥타브 튐 수]}, "range": {...}}
사용: python -m soma_flow.data.singing_hi_index [--workers 12]   (이미 있으면 새 구절만 더함)"""
import argparse
import os
from soma_flow.paths import SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import os
from soma_flow.data.audio_spec import SING_DIR as DATA
PATH = os.path.join(DATA, "hi_index.json")


def stats(p):
    try:
        f = np.load(p)["f0"].astype(np.float32)
    except Exception:
        return None
    v = f[f > 50]
    if len(v) < 20:
        return [0, 0, 0, 0, 0, 0]
    st = 12 * np.log2(v / 440.0)
    jumps = int((np.abs(np.diff(st)) > 9).sum())             # 이웃 프레임과 9반음 넘게 = 옥타브 튐 의심
    p50, p90, p99 = np.percentile(v, [50, 90, 99])
    return [round(float(p50), 1), round(float(p90), 1), round(float(p99), 1),
            round(float((v > 500).mean()), 4), round(float((v > 600).mean()), 4), jumps]


def load():
    if not os.path.exists(PATH):
        return None
    return json.load(open(PATH, encoding="utf-8"))


def hi_factor(e, boost=3.0):
    """뽑힘 가중치 배수: 600Hz 위 프레임이 20% 이상인 구절은 1+boost 배, 그 사이는 비례"""
    if not e:
        return 1.0
    return 1.0 + boost * min(1.0, e[4] / 0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    from soma_flow.training.singing_data import clean_rows
    rows = clean_rows([json.loads(l) for l in open(os.path.join(DATA, "manifest.jsonl"), encoding="utf-8")])
    old = load() or {"clips": {}}
    clips = old["clips"]
    todo = [r for r in rows if r["id"] not in clips]
    print(f"구절 {len(rows)}개 · 이미 {len(clips)} · 새로 {len(todo)}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (r, s) in enumerate(zip(todo, ex.map(lambda r: stats(r["path"]), todo))):
            if s is not None:
                clips[r["id"]] = s
            if i % 20000 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    # 학습 데이터 음역(구절 p50·p90 를 프레임 수 무게 없이 모은 대략값) — 커버 키 판단 기준
    src = {r["id"]: r["src"] for r in rows}
    sing = [v for k, v in clips.items() if src.get(k) not in ("vctk", "speech_ko", "speech_zh", "speech_ja") and v[0] > 0]
    p50 = np.array([v[0] for v in sing]); p90 = np.array([v[1] for v in sing]); p99 = np.array([v[2] for v in sing])
    rng = dict(n=len(sing), p50_median=float(np.median(p50)), p90_p95=float(np.percentile(p90, 95)),
               p99_p95=float(np.percentile(p99, 95)), clips_p90_over600=int((p90 > 600).sum()),
               clips_frac600_over20pct=int(sum(1 for v in sing if v[4] >= 0.2)),
               clips_with_jumps=int(sum(1 for v in sing if v[5] > 0)))
    tmp = PATH + ".tmp"
    json.dump(dict(clips=clips, range=rng), open(tmp, "w", encoding="utf-8"))
    os.replace(tmp, PATH)
    print("완료:", json.dumps(rng, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
