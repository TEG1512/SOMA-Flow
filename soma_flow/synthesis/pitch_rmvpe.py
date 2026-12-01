"""노래용 음높이 추출: RMVPE(노래 보컬에 강함, RVCCoverStudio 와 같은 모델) + 옥타브 튐 보정.
harvest 는 고음(600Hz 위)에서 옥타브를 잘못 잡는 일이 많았다(rKQptWhAvO0 커버: 800Hz 위 옥타브 오류 17%).

  f0_mel(y16, nf)  → 멜 프레임(512/44100초) nf 개에 맞춘 f0(Hz, 무성=0)
  clean_f0(f0)     → 짧은 유성 조각(60ms 미만) 삭제 + 이웃 중앙값에서 9반음 넘게 튄 프레임 = 옥타브 오류
                     → 한 옥타브 옮겨 맞으면 옮기고(고음 보존), 아니면 지운다
RMVPE 를 못 쓰면 harvest + 같은 보정."""
import importlib.util
import os
from soma_flow.paths import SOMA_DATA_ROOT, SOMA_EXT_ROOT
import os

import numpy as np
import os

RMVPE_PY = os.path.join(SOMA_EXT_ROOT, r"ApplioV3.6.3\rvc\lib\predictors\RMVPE.py")
RMVPE_PT = os.path.join(SOMA_EXT_ROOT, r"ApplioV3.6.3\rvc\models\predictors\rmvpe.pt")
SR_MEL, HOP_MEL = 44100, 512
_P = {}


def _rmvpe(dev):
    key = str(dev)
    if key not in _P:
        if not (os.path.exists(RMVPE_PY) and os.path.exists(RMVPE_PT)):
            _P[key] = None
        else:
            spec = importlib.util.spec_from_file_location("_soma_rmvpe", RMVPE_PY)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            _P[key] = m.RMVPE0Predictor(RMVPE_PT, device=key)
    return _P[key]


def clean_f0(f0, hop_s=0.01, min_voiced_s=0.06, jump_st=9.0):
    f = np.asarray(f0, np.float64).copy()
    v = f > 50
    f[~v] = 0
    n, i, k = len(f), 0, max(1, int(round(min_voiced_s / hop_s)))
    while i < n:                                   # 짧은 유성 조각 삭제
        if v[i]:
            j = i
            while j < n and v[j]:
                j += 1
            if j - i < k:
                f[i:j] = 0
            i = j
        else:
            i += 1
    v = f > 50
    if v.sum() < 20:
        return f.astype(np.float32)
    from scipy.ndimage import median_filter
    st = np.zeros_like(f); st[v] = 12 * np.log2(f[v] / 440.0)
    fill = np.median(st[v])
    win = max(5, int(round(0.3 / hop_s)) | 1)
    med = median_filter(np.where(v, st, fill), size=win)
    d = st - med
    bad = v & (np.abs(d) > jump_st)
    for sgn in (-1, 1):                            # 한 옥타브 옮기면 맞는 경우 → 옮김
        fix = bad & (np.abs(d + sgn * 12) <= 3)
        f[fix] = f[fix] * 2.0 ** (sgn)
        bad &= ~fix
    f[bad] = 0
    return f.astype(np.float32)


def f0_16k(y16, dev="cuda:0", method="rmvpe"):
    """10ms 간격 f0, (f0, 방식). method: rmvpe(기본) | harvest"""
    y16 = np.asarray(y16, np.float32)
    p = None
    try:
        p = _rmvpe(dev) if method == "rmvpe" else None
    except Exception as e:
        print("[RMVPE 사용 불가 → harvest]", repr(e), flush=True)
    if p is not None:
        out, step = [], 16000 * 30
        for s in range(0, len(y16), step):
            seg = y16[s:s + step]
            if len(seg) < 1600:
                out.append(np.zeros(len(seg) // 160 + 1)); continue
            out.append(np.asarray(p.infer_from_audio(seg, thred=0.03), np.float64))
        return np.concatenate(out), "rmvpe"
    import pyworld as pw
    x = y16.astype(np.float64)
    f, t = pw.harvest(x, 16000, f0_floor=65, f0_ceil=1100, frame_period=10)
    return pw.stonemask(x, f, t, 16000), "harvest"


def f0_mel(y16, nf, dev="cuda:0", clean=True, method="rmvpe"):
    """멜 프레임 nf 개에 맞춘 f0(Hz). 유성/무성 경계는 가장 가까운 프레임 값으로(보간 없음 → 무성 0 유지)."""
    f, how = f0_16k(y16, dev, method)
    if clean:
        f = clean_f0(f)
    t = (np.arange(nf) + 0.5) * HOP_MEL / SR_MEL
    j = np.clip(np.round(t / 0.01).astype(np.int64), 0, len(f) - 1)
    return f[j].astype(np.float32), how
