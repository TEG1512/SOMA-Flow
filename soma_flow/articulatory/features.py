"""SOMA Flow V8 발성 기관(조음·발성) 벡터 — 원천-필터(source-filter) 모델에 따라 소리에서 기관 상태를 프레임마다 추정.

사람 목소리 = 성대 음원(source) × 성도 필터(filter) × 입술 방사. 각 기관은 소리에 서로 다른 흔적을 남긴다:
  [0] vtl     성도 길이(cm)          ← 포먼트 간격 ΔF (균일관 근사: F_i = (2i-1)c/4L 의 회귀)
  [1] F1      턱 벌림·혀 높이         ← 첫 포먼트(로그 Hz)
  [2] F2      혀 앞뒤·입술 둥글기     ← 둘째 포먼트
  [3] F3      입술 둥글기·혀끝        ← 셋째 포먼트
  [4] h1h2    성대 열림 비율(OQ)·긴장 ← 첫 두 배음 크기 차(dB) — 크면 느슨/숨 섞인 발성, 작으면 눌린 발성
  [5] tilt    성대 닫힘 속도·성량     ← 음원 스펙트럼 기울기(dB/옥타브, 0.5~5kHz)
  [6] aper    기식·숨 섞임           ← 배음 사이 잡음 비율(배음 봉우리 대비 골짜기, 1~4kHz)
  [7] nasal   연구개 열림(비강 결합)  ← 250Hz 부근 비강 공명 대비 F1 대역
  [8] ps      폐 압력(성량)           ← 프레임 에너지(dB, 클립 최대 기준)
  [9] voiced  성대 진동 여부
값은 무성 프레임에서 0, 정규화(평균 0·표준편차 1)는 학습 때 ARTIC_STATS 로.
같은 추정기를 물리 발성 기관 엔진 출력에도 쓴다 → "기관을 바꾸면 → 이 값이 이렇게 바뀜 → 모델이 그 값대로 소리를 냄".
사용: python -m soma_flow.articulatory.features extract [--workers 10] · stats · check"""
import argparse
import os
from soma_flow.paths import SOMA_DATA_ROOT, SOMA_EXT_ROOT
import glob
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import os
SR, NFFT = 44100, 2048
NA = 10
NAMES = ["vtl", "F1", "F2", "F3", "h1h2", "tilt", "aper", "nasal", "ps", "voiced"]
OUT = os.path.join(SOMA_DATA_ROOT, r"artic_v8")
STATS = os.path.join(OUT, "stats.json")
DONE = os.path.join(OUT, "extract_done")
_FB = {}


def _inv_basis():
    """로그 멜(128) → 선형 진폭 스펙트럼(1025) 근사 (멜 필터 의사역행렬)"""
    if "B" not in _FB:
        import librosa
        M = librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=128, fmin=0, fmax=SR / 2)
        _FB["B"] = np.linalg.pinv(M).clip(min=0).astype(np.float32)
        _FB["f"] = np.linspace(0, SR / 2, NFFT // 2 + 1).astype(np.float32)
    return _FB["B"], _FB["f"]


def frames(mel, f0):
    """mel (T,128) 로그 멜, f0 (T,) Hz → (T, NA) float32"""
    mel = np.asarray(mel, np.float32); f0 = np.asarray(f0, np.float32)[:len(mel)]
    T = min(len(mel), len(f0))
    mel, f0 = mel[:T], f0[:T]
    B, f = _inv_basis()
    S = np.maximum(np.exp(mel) @ B.T, 1e-7)                          # (T,1025)
    L = 20 * np.log10(S)
    out = np.zeros((T, NA), np.float32)
    e = 10 * np.log10((np.exp(mel) ** 2).mean(1) + 1e-12)
    out[:, 8] = e - e.max()
    v = f0 > 50
    out[:, 9] = v
    if not v.any():
        return out
    # 성도 필터 포락선: 켑스트럼 리프터링(배음 제거)
    C = np.fft.irfft(L, axis=1)
    lift = np.zeros(C.shape[1], np.float32); q = 30; lift[:q] = 1; lift[-q + 1:] = 1
    Env = np.fft.rfft(C * lift, axis=1).real[:, :L.shape[1]]
    df = f[1]
    lpcm = f <= 5512.5
    for t in np.nonzero(v)[0]:
        en = Env[t]
        # 포먼트: 0~5.5kHz 파워 스펙트럼 → 자기상관 → LPC(12차) 근 (표준 포먼트 추정)
        P_ = S[t, lpcm] ** 2
        r = np.fft.irfft(P_)[:13]
        fm = _lpc_formants(r, 2 * f[lpcm][-1])
        # 신뢰도: 배음 간격(f0)이 F1 에 가까우면 포락선이 배음에 끌려 포먼트가 틀린다 → 못 찾은 것으로
        if len(fm) >= 3 and fm[0] < 1.4 * f0[t]:
            fm = fm[1:] if len(fm) >= 4 and fm[1] >= 1.4 * f0[t] else np.zeros(0)
        if len(fm) >= 3:
            fm = fm[:3]
            out[t, 1:4] = np.log(fm)
            i = np.arange(1, 4); fd = np.sum((2 * i - 1) * fm) / np.sum((2 * i - 1) ** 2) * 2   # ΔF
            out[t, 0] = np.clip(35000 / (2 * fd), 8, 24)
        else:
            out[t, 9] = 0.5                                   # 유성이지만 포먼트를 못 찾음 → 조음 값 0 으로
        # 음원: 배음 H1, H2 (원 스펙트럼 L 에서, 포락선 보정 = 음원 쪽 값)
        h = []
        for k in (1, 2):
            j = int(round(f0[t] * k / df)); w = max(1, int(f0[t] * .15 / df))
            h.append(L[t, max(0, j - w):j + w + 1].max() - en[min(j, len(en) - 1)])
        out[t, 4] = h[0] - h[1] if not (len(fm) >= 1 and fm[0] < 2.2 * f0[t]) else 0.0   # F1 이 H2 를 키우면 H1−H2 무효
        # 기울기: 0.5~5kHz 포락선 회귀(옥타브당 dB)
        m = (f > 500) & (f < 5000)
        out[t, 5] = np.polyfit(np.log2(f[m]), en[m], 1)[0]
        # 숨 섞임: 1~4kHz 배음 봉우리 vs 골짜기
        ks = np.arange(max(2, int(1000 / f0[t])), int(4000 / f0[t]))
        if len(ks) > 2:
            pkv = [L[t, int(round(k * f0[t] / df))] for k in ks]
            vlv = [L[t, int(round((k + .5) * f0[t] / df))] for k in ks]
            out[t, 6] = -(np.mean(pkv) - np.mean(vlv))
        # 비강: 200~350Hz vs 450~900Hz 포락선
        out[t, 7] = en[(f > 200) & (f < 350)].mean() - en[(f > 450) & (f < 900)].mean()
    bad = out[:, 9] == .5
    out[bad, 0:4] = 0; out[bad, 9] = 1
    out[~v, :8] = 0
    return out


def _lpc_formants(r, fs):
    """자기상관 r(13) → Levinson → 근 → 포먼트(Hz, 대역폭 < 500Hz, 90Hz 위)"""
    p = len(r) - 1
    if r[0] <= 0:
        return np.zeros(0)
    a = np.zeros(p + 1); a[0] = 1; e = r[0]
    for i in range(1, p + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / e
        a[1:i + 1] = a[1:i + 1] + k * a[i - 1::-1][:i]
        e *= (1 - k * k)
        if e <= 0:
            return np.zeros(0)
    z = np.roots(a); z = z[np.imag(z) > 0]
    fr = np.angle(z) * fs / (2 * np.pi); bw = -np.log(np.abs(z)) * fs / np.pi
    o = np.argsort(fr); fr, bw = fr[o], bw[o]
    return fr[(fr > 90) & (bw < 500)]


def key(p):
    return hashlib.md5(p.encode("utf-8")).hexdigest()[:20]


def path_of(p):
    return os.path.join(OUT, key(p)[:2], key(p) + ".npy")


def _valid(a):
    return isinstance(a, np.ndarray) and a.ndim == 2 and a.shape[1] == NA and len(a) > 0 and bool(np.isfinite(a).all())


def _ok(q):
    """저장 파일이 온전한가 (쓰다 만 파일·NaN·모양 틀림 → False)"""
    try:
        return _valid(np.load(q))
    except Exception:
        return False


def _save(q, a):
    """원자적 저장: 임시 파일에 다 쓴 뒤 이름만 바꾼다 → 중간에 끊겨도 반쪽 .npy 가 남지 않음"""
    os.makedirs(os.path.dirname(q), exist_ok=True)
    tmp = q[:-4] + f".{os.getpid()}.tmp.npy"
    np.save(tmp, a)
    os.replace(tmp, q)


_PK = {}


def _packed():
    """artic_pack 이 만든 합친 파일(메모리에 한 번 올림). 없으면 None. LUNA_ARTIC_MMAP=1 이면 통째로 올리지 않고 mmap."""
    if "d" not in _PK:
        _PK["d"] = None
        di, dd = os.path.join(OUT, "packed_index.npz"), os.path.join(OUT, "packed_data.npy")
        if os.environ.get("LUNA_ARTIC_PACK", "1") != "0" and os.path.exists(di) and os.path.exists(dd):
            try:
                z = np.load(di)
                data = np.load(dd, mmap_mode="r" if os.environ.get("LUNA_ARTIC_MMAP") == "1" else None)
                _PK["d"] = (data, {k: (int(o), int(n)) for k, o, n in zip(z["keys"].tolist(), z["off"], z["len"])})
            except Exception:
                _PK["d"] = None
    return _PK["d"]


def get(p):
    """학습용 읽기. 없거나 깨진 파일은 None (= 그 클립은 발성 기관 입력 없음) — 학습이 멈추지 않게"""
    pk = _packed()
    if pk is not None:
        hit = pk[1].get(key(p))
        if hit is not None:
            o, n = hit
            return np.asarray(pk[0][o:o + n], np.float32)
    q = path_of(p)
    if not os.path.exists(q):
        return None
    try:
        a = np.load(q)
    except Exception:
        return None
    return a.astype(np.float32) if _valid(a) else None


def _one(p):
    q = path_of(p)
    if os.path.exists(q):
        if _ok(q):
            return 1
        try:
            os.remove(q)                               # 깨진 파일 → 지우고 다시 추출
        except OSError:
            pass
    try:
        d = np.load(p)
        import torch
        torch.set_num_threads(1)
        from soma_flow.articulatory.features_torch import frames as _vf      # 같은 계산을 묶음으로(약 10배 빠름, 경계 프레임 0.07%만 차이)
        a = _vf(d["mel"].astype(np.float32), d["f0"].astype(np.float32), "cpu")
        a = np.nan_to_num(np.asarray(a, np.float32)).astype(np.float16)
        if not _valid(a):
            return 0
        _save(q, a)
        return 1
    except Exception:
        return 0


def all_paths():
    from soma_flow.models.ssl_units import all_rows
    ps = [r["path"] for r in all_rows()]
    from soma_flow.models.unified_flow import SING_DIR
    mp = os.path.join(SING_DIR, "manifest.jsonl")
    if os.path.exists(mp):
        ps += [json.loads(l)["path"] for l in open(mp, encoding="utf-8")]
    svs_glob = os.environ.get("SOMA_SVS_GLOB", os.path.join(SOMA_DATA_ROOT, "svs*", "**", "rows.jsonl"))
    for r in glob.glob(svs_glob, recursive=True):
        ps += [json.loads(l)["path"] for l in open(r, encoding="utf-8")]
    return sorted(set(ps))


def cmd_extract(a):
    from concurrent.futures import ProcessPoolExecutor
    ps = all_paths()
    if a.limit:
        ps = [ps[i] for i in np.random.default_rng(1).choice(len(ps), min(a.limit, len(ps)), replace=False)]
    print(f"클립 {len(ps)}개", flush=True)
    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(_one, ps, chunksize=64)):
            n += r
            if i % 20000 == 0:
                print(f"  {i}/{len(ps)} · 성공 {n}", flush=True)
    print(f"추출 끝: {n}/{len(ps)}", flush=True)
    if not os.path.exists(STATS) or not a.limit:     # 전체 추출 뒤엔 전체 데이터로 통계를 다시
        cmd_stats(a)
    if not a.limit:
        open(DONE, "w").write(str(n))


def _check(p):
    """검사 워커: 0 정상 · 1 없음 · 2 깨짐(지움)"""
    q = path_of(p)
    if not os.path.exists(q):
        return 1
    if _ok(q):
        return 0
    try:
        os.remove(q)
    except OSError:
        pass
    return 2


def cmd_verify(a):
    """전수 검사: 남은 임시 파일 정리 → 깨진 .npy 삭제 → 없거나 깨졌던 클립만 다시 추출"""
    from concurrent.futures import ProcessPoolExecutor
    for t in glob.glob(os.path.join(OUT, "*", "*.tmp.npy")):
        try:
            os.remove(t)
        except OSError:
            pass
    ps = all_paths()
    if getattr(a, "limit", 0):
        ps = ps[:a.limit]
    bad, miss = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for p, r in zip(ps, ex.map(_check, ps, chunksize=256)):
            (bad if r == 2 else miss if r == 1 else []).append(p)
    print(f"검사: {len(ps)}개 중 깨짐 {len(bad)} · 없음 {len(miss)}", flush=True)
    redo = bad + miss
    if redo:
        with ProcessPoolExecutor(a.workers) as ex:
            n = sum(ex.map(_one, redo, chunksize=16))
        print(f"다시 추출: {n}/{len(redo)} 성공 (실패분은 학습 때 '입력 없음'으로 처리)", flush=True)
    json.dump(dict(total=len(ps), corrupt=len(bad), missing=len(miss)), open(os.path.join(OUT, "verify.json"), "w"))


def cmd_stats(a):
    if not getattr(a, "no_verify", False) and not getattr(a, "limit", 0):
        cmd_verify(a)                                  # 통계·학습 전에 반드시 전수 검사
    rng = np.random.default_rng(0)
    fs = [f for f in glob.glob(os.path.join(OUT, "*", "*.npy")) if not f.endswith(".tmp.npy")]
    X = []
    for f in rng.choice(fs, min(6500, len(fs)), replace=False):
        try:
            x = np.load(f)
        except Exception:
            continue
        if _valid(x):
            X.append(x.astype(np.float32))
        if len(X) >= 6000:
            break
    X = np.concatenate(X); X = X[X[:, 9] > .5]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    F = X[X[:, 0] > 0]                                # 포먼트 4채널은 찾은 프레임만으로
    mu[:4], sd[:4] = F[:, :4].mean(0), F[:, :4].std(0) + 1e-6
    mu[9], sd[9] = 0, 1
    json.dump(dict(names=NAMES, mean=mu.tolist(), std=sd.tolist(), n=int(len(X))), open(STATS, "w"), indent=1)
    print("통계:", {n: (round(float(m), 2), round(float(s), 2)) for n, m, s in zip(NAMES, mu, sd)}, flush=True)


def norm(a, st=None):
    """(T,NA) → 정규화 (유성 아닌 프레임의 조음 값은 0)"""
    st = st or json.load(open(STATS))
    mu, sd = np.array(st["mean"], np.float32), np.array(st["std"], np.float32)
    z = np.clip((a - mu) / sd, -4, 4)
    z[a[:, 9] < .5, :8] = 0
    z[a[:, 0] <= 0, :4] = 0
    z[:, 9] = a[:, 9]
    return z.astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "stats", "verify"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="일부만(사전 시험용)")
    ap.add_argument("--no-verify", action="store_true", help="stats 전 전수 검사 생략")
    a = ap.parse_args()
    dict(extract=cmd_extract, stats=cmd_stats, verify=cmd_verify)[a.cmd](a)


# ── 학습·합성 연결 ─────────────────────────────────────────────────────────
CLIP = [0, 4, 5, 6, 7]                 # 기관 상수(문장 중앙값): 성도 길이 · H1−H2 · 기울기 · 숨 섞임 · 비강
DIM = NA + len(CLIP) + 2               # 프레임 10 + 기관 상수 5 + [프레임 있음, 상수 있음]
_ST = {}


def _stats():
    if "s" not in _ST:
        _ST["s"] = json.load(open(STATS)) if os.path.exists(STATS) else None
    return _ST["s"]


def clip_const(z):
    """정규화된 프레임 (T,NA) → 기관 상수 (5,) (유성 프레임 중앙값)"""
    v = (z[:, 9] > .5) & (z[:, 0] != 0)
    return np.median(z[v][:, CLIP], 0) if v.sum() >= 5 else np.zeros(len(CLIP), np.float32)


def pack(z, frame_on=1.0, const_on=1.0, const=None):
    """(T,NA) 정규화 프레임 → (T,DIM)"""
    T = len(z)
    c = clip_const(z) if const is None else np.asarray(const, np.float32)
    return np.concatenate([z * frame_on, np.tile(c * const_on, (T, 1)), np.full((T, 1), frame_on), np.full((T, 1), const_on)], 1).astype(np.float32)


def batch(rows, T, dev, p_noframe=0.3, p_none=0.15):
    """학습 배치 (B,T,DIM). 측정값이 없거나 drop 이면 0(= 모름)."""
    import random as _r
    import torch
    st = _stats()
    out = np.zeros((len(rows), T, DIM), np.float32)
    if st is None:
        return torch.from_numpy(out).to(dev)
    for i, r in enumerate(rows):
        a = get(r["path"])
        if a is None or _r.random() < p_none:
            continue
        z = norm(a, st)[:T]
        out[i, :len(z)] = pack(z, 0.0 if _r.random() < p_noframe else 1.0)
    return torch.from_numpy(out).to(dev)


def from_audio(y, sr=SR):
    """합성(물리 엔진 등) 파형 → 정규화 프레임 (T,NA)"""
    import pyworld as pw
    import torch
    from soma_flow.models.vocoder import mel as to_mel
    y = np.asarray(y, np.float32)
    f, _ = pw.harvest(y.astype(np.float64), sr, f0_floor=60, f0_ceil=1100, frame_period=512 / sr * 1000)
    with torch.inference_mode():
        m = to_mel(torch.from_numpy(y)[None])[0].T.cpu().numpy()
    return norm(frames(m, f), _stats())


def const_only(const, N, dev):
    """합성 때: 기관 상수만 (프레임 궤적은 모름) → (1,N,DIM)"""
    import torch
    z = np.zeros((N, NA), np.float32)
    return torch.from_numpy(pack(z, 0.0, 1.0, const))[None].to(dev)
