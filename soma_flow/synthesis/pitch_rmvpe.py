"""노래용 음높이 추출: RMVPE(노래 보컬에 강함, RVCCoverStudio 와 같은 모델) + 옥타브 튐 보정.
harvest 는 고음(600Hz 위)에서 옥타브를 잘못 잡는 일이 많았다(고음 구간 옥타브 오류 17%).

  f0_mel(y16, nf)       → 멜 프레임(512/44100초) nf 개에 맞춘 f0(Hz, 무성=0)
  f0_track_16k(y, sr)   → 트랙 전체에서 10ms f0 를 1회 추출 + clean_f0 (창 경계 단절 제거)
  slice_f0_mel(f,s0,nf) → 전체 트랙 10ms f0 에서 샘플 위치 s0 · 멜 프레임 nf 개 구간 슬라이싱
  clean_f0(f0)          → 유성 섬(voiced island) 내부 연속 런 기준으로 옥타브 오류·짧은 급튐(fix_blips) 보정
RMVPE 를 못 쓰면 harvest + 같은 보정."""
import importlib.util
import os

import numpy as np

from soma_flow.paths import SOMA_EXT_ROOT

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


def clean_f0(f0, hop_s=0.01, min_voiced_s=0.03, jump_st=9.0, max_gap_s=0.03):
    """유성 섬(voiced island) 내부에서만 연속 런 기준으로 옥타브 튐·고립 잡음을 보정한다.
    예전 방식(무성을 곡 전체 중앙값 fill 로 메운 뒤 310ms 중앙값 필터)은 쉼 앞뒤의 진짜 고음(700Hz+)을
    중앙값 대비 +12반음 오류로 오판해 반옥타브로 꺾거나 지웠다."""
    f = np.asarray(f0, np.float64).copy()
    v = f > 50
    f[~v] = 0.0
    n, i, k = len(f), 0, max(1, int(round(min_voiced_s / hop_s)))
    while i < n:                                   # 30ms 미만 극단적 잡음 조각만 삭제(짧은 스타카토 고음 보존)
        if v[i]:
            j = i
            while j < n and v[j]:
                j += 1
            if j - i < k:
                f[i:j] = 0.0
            i = j
        else:
            i += 1
    v = f > 50
    if v.sum() < 20:
        return f.astype(np.float32)
    st = np.full(n, np.nan)
    st[v] = 12.0 * np.log2(f[v] / 440.0)
    half = max(2, int(round(0.15 / hop_s)))
    gap_k = max(1, int(round(max_gap_s / hop_s)))
    max_glitch = max(2, int(round(0.06 / hop_s)))
    # 쉼(> max_gap_s)으로 나뉜 유성 섬 단위로 분리 — 쉼 너머 다른 음의 높이를 섞지 않는다
    islands = []
    i = 0
    while i < n:
        if v[i]:
            a = i
            while i < n:
                if v[i]:
                    b = i + 1; i += 1
                else:
                    g0 = i
                    while i < n and not v[i]:
                        i += 1
                    if i >= n or (i - g0) > gap_k:
                        break
            islands.append((a, b))
        else:
            i += 1
    for a, b in islands:
        vi = np.where(v[a:b])[0] + a
        if len(vi) < 3:
            continue
        # 이웃 프레임 차 <= 5.5반음은 연속 경사(글리산도·스쿱)로 하나의 런에 묶음
        runs = [[vi[0]]]
        for idx in vi[1:]:
            if abs(st[idx] - st[runs[-1][-1]]) <= 5.5:
                runs[-1].append(idx)
            else:
                runs.append([idx])
        if len(runs) == 1:
            continue
        anchor_runs = [r for r in runs if len(r) > max_glitch] or [max(runs, key=len)]
        anchor_set = {x for r in anchor_runs for x in r}
        for run in runs:
            if run[0] in anchor_set:
                continue
            r0, r1 = run[0], run[-1]
            left_a = [x for x in anchor_set if r0 - half <= x < r0]
            right_a = [x for x in anchor_set if r1 < x <= r1 + half]
            nb = ([st[max(left_a)]] if left_a else []) + ([st[min(right_a)]] if right_a else [])
            if not nb:
                continue
            ref = float(np.median(nb))
            diff = float(np.median(st[run])) - ref
            if abs(diff) <= jump_st:
                continue
            fixed = False
            for sgn in (-1, 1):                    # 한 옥타브 옮겨 2.5반음 안으로 붙으면 옥타브 교정
                if abs(diff + sgn * 12.0) <= 2.5:
                    f[run] = f[run] * (2.0 ** sgn)
                    st[run] = st[run] + sgn * 12.0
                    fixed = True
                    break
            if not fixed:
                if left_a and right_a:             # 모음 한가운데 낀 오류는 구멍(0) 대신 양쪽 앵커 사이 보간
                    la, ra = max(left_a), min(right_a)
                    f[run] = np.exp(np.interp(run, [la, ra], [np.log(f[la]), np.log(f[ra])]))
                    st[run] = 12.0 * np.log2(f[run] / 440.0)
                else:
                    f[run] = 0.0
                    st[run] = np.nan
                    v[run] = False
    if os.environ.get("LUNA_F0_BLIP", "1") != "0":
        f = fix_blips(f, hop_s)
    return f.astype(np.float32)


def fix_blips(f, hop_s=0.01, max_s=0.08, ctx_s=0.15, dev_st=5.5):
    """짧게(80ms 이하) 튀었다 돌아오는 구간 = 추출 오류. 앞뒤 150ms 중앙값에서 dev_st 넘게 벗어난 짧은 조각을
    옥타브 이동으로 맞으면(1.5반음 안) 옮기고, 아니면 앞뒤 값 사이를 이어 그린다(유성은 유지).
    오른쪽 복귀 지점이 1프레임 고립 꼬리인 경우는 제외해 진짜 짧은 장식음/하강을 뒤집지 않는다."""
    f = np.asarray(f, np.float64).copy()
    v = f > 50
    n = len(f)
    if v.sum() < 20:
        return f
    st = np.full(n, np.nan); st[v] = 12 * np.log2(f[v] / 440.0)
    mx, cx = max(1, int(round(max_s / hop_s))), max(2, int(round(ctx_s / hop_s)))
    i = 1
    while i < n - 1:
        if not v[i]:
            i += 1; continue
        if v[i - 1] and abs(st[i] - st[i - 1]) > dev_st:
            j = i
            while j < n and v[j] and j - i <= mx and abs(st[j] - st[i]) < dev_st:
                j += 1
            right_ok = j < n and v[j] and (j + 1 < n and v[j + 1]) and abs(st[j] - st[i - 1]) < dev_st
            if j - i <= mx and right_ok:
                lo, hi = max(0, i - cx), min(n, j + cx)
                ctx = np.concatenate([st[lo:i], st[j:hi]]); ctx = ctx[~np.isnan(ctx)]
                if len(ctx):
                    ref = np.median(ctx); seg = st[i:j]
                    for sh in (-12, 12):
                        if np.all(np.abs(seg + sh - ref) <= 1.5 + abs(seg - np.median(seg)).max()):
                            f[i:j] *= 2.0 ** (sh / 12); break
                    else:
                        f[i:j] = np.exp(np.linspace(np.log(f[i - 1]), np.log(f[j]), j - i + 2)[1:-1])
                    st[i:j] = 12 * np.log2(f[i:j] / 440.0)
                i = j; continue
        i += 1
    return f


def soften_high(f, key_st=0.0, limit_hz=650.0, max_st=3.5):
    """모델 음역 위 고음을 모델 입력에서만 부드럽게 누른다(키 반영 뒤 기준, 선택 옵션).
    limit 위 반음 거리 d → d/2, 최대 max_st 만큼만 내림."""
    f = np.asarray(f, np.float64).copy()
    if not limit_hz or limit_hz <= 0:
        return f.astype(np.float32), 0.0
    v = f > 50
    g = f * 2.0 ** (key_st / 12)
    over = v & (g > limit_hz)
    if not over.any():
        return f.astype(np.float32), 0.0
    d = 12 * np.log2(g[over] / limit_hz)
    down = np.minimum(d / 2, max_st)
    f[over] = f[over] * 2.0 ** (-down / 12)
    return f.astype(np.float32), float(over.mean())


def f0_16k(y16, dev="cuda:0", method="rmvpe"):
    """10ms 간격 f0, (f0, 방식). method: rmvpe(기본) | harvest.
    긴 오디오는 30초 청크 양쪽에 0.5초 문맥 패딩을 붙여 경계 끊김을 없앤다."""
    y16 = np.asarray(y16, np.float32)
    p = None
    try:
        p = _rmvpe(dev) if method == "rmvpe" else None
    except Exception as e:
        print("[RMVPE 사용 불가 → harvest]", repr(e), flush=True)
    if p is not None:
        n_tot = len(y16)
        step = 16000 * 30
        if n_tot <= step:
            if n_tot < 1600:
                return np.zeros(n_tot // 160 + 1, np.float64), "rmvpe"
            return np.asarray(p.infer_from_audio(y16, thred=0.03), np.float64), "rmvpe"
        pad_s = 8000                               # 0.5초 문맥 패딩(50프레임)
        out = []
        for s in range(0, n_tot, step):
            e = min(n_tot, s + step)
            a = max(0, s - pad_s)
            b = min(n_tot, e + pad_s)
            seg = y16[a:b]
            n_exp = int(np.ceil((e - s) / 160)) if e < n_tot else (e - s) // 160 + 1
            if len(seg) < 1600:
                out.append(np.zeros(n_exp, np.float64)); continue
            f_seg = np.asarray(p.infer_from_audio(seg, thred=0.03), np.float64)
            drop_l = (s - a) // 160
            sl = f_seg[drop_l:drop_l + n_exp]
            if len(sl) < n_exp:
                sl = np.pad(sl, (0, n_exp - len(sl)))
            out.append(sl)
        return np.concatenate(out), "rmvpe"
    import pyworld as pw
    x = y16.astype(np.float64)
    f, t = pw.harvest(x, 16000, f0_floor=65, f0_ceil=1100, frame_period=10)
    return pw.stonemask(x, f, t, 16000), "harvest"


def f0_track_16k(y, sr=SR_MEL, dev="cuda:0", clean=True, method="rmvpe"):
    """트랙 전체에서 10ms f0 를 1회 추출 + clean_f0 (창 경계 단절·중앙값 흔들림 제거)."""
    import torch
    import torchaudio
    y = np.asarray(y, np.float32)
    pk = float(np.abs(y).max())
    yn = y / pk * 0.9 if pk > 1e-5 else y
    y16 = yn if sr == 16000 else torchaudio.functional.resample(torch.from_numpy(yn), sr, 16000).numpy()
    f, how = f0_16k(y16, dev=dev, method=method)
    if clean:
        f = clean_f0(f)
    return f.astype(np.float32), how


def slice_f0_mel(f10ms, s0, nf, sr=SR_MEL):
    """전체 트랙 10ms f0 에서 샘플 위치 s0 시작 · 멜 프레임 nf 개 구간의 f0(Hz) 슬라이싱."""
    t = s0 / float(sr) + (np.arange(nf) + 0.5) * HOP_MEL / SR_MEL
    j = np.clip(np.round(t / 0.01).astype(np.int64), 0, len(f10ms) - 1)
    return f10ms[j].astype(np.float32)


def f0_mel(y16, nf, dev="cuda:0", clean=True, method="rmvpe"):
    """멜 프레임 nf 개에 맞춘 f0(Hz). 유성/무성 경계는 가장 가까운 프레임 값으로(보간 없음 → 무성 0 유지)."""
    f, how = f0_16k(y16, dev, method)
    if clean:
        f = clean_f0(f)
    t = (np.arange(nf) + 0.5) * HOP_MEL / SR_MEL
    j = np.clip(np.round(t / 0.01).astype(np.int64), 0, len(f) - 1)
    return f[j].astype(np.float32), how
