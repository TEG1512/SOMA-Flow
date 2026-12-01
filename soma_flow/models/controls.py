"""(다) 목소리 조절값 측정기 — 클립 한 개(학습용 멜 + f0)에서 사람이 알아듣는 목소리 특성 11개를 잰다.

파형 없이 학습 npz(44.1 kHz BigVGAN 128밴드 log 멜, f0) 만으로 잰다 → 모든 원천(스튜디오·kspon·다국어·증강)에 똑같이 적용.
  pitch      평소 음높이 (log Hz, 유성 중앙값)
  pitch_var  억양 폭 (반음, p90-p10)
  jitter     음높이 미세 흔들림 (센트, 2반음 이하 프레임 차 중앙값)  — 떨림·거칠기
  hnr        배음 대 잡음비 근사 (dB). 멜 → 0~1.6 kHz 선형 스펙트럼으로 펴서 k·f0 자리 에너지 / 배음 사이 에너지.
             낮을수록 허스키·쉰 소리
  vtl        성도 길이 (cm). 멜 파워 → 0~5.5 kHz 선형 스펙트럼 → 자기상관(IFFT) → LPC(12차) → 포먼트 F1~F4
             → Lk=(2k-1)c/(4Fk) 평균.  짧을수록 작은 몸
  f1, f2     포먼트 (Hz) — 입 벌림, 혀 앞뒤
  bright     스펙트럼 무게중심 (kHz)
  tilt       고음 배음 세기 (dB, 4–7.5k 대 0–1k)  — 쨍함 ↔ 부드러움
  breathy    숨 섞임 (유성 프레임 2–6 kHz 평탄도)
  nasal      콧소리 근사 (dB, 250–450 Hz 대 600–1200 Hz)
  dynamic    세기 변화 폭 (dB)
주의: 멜에서 잰 근사값이다(특히 hnr, vtl). 절댓값보다 '사람끼리의 차이'를 잡는 용도.

사용
  python -m soma_flow.models.controls build [--workers 8]   # 모든 학습 클립의 조절값 → $SOMA_DATA_ROOT/v6_ctl\ctl.npz (이어서 실행 가능)
  python -m soma_flow.models.controls test                   # 증강 배율별로 vtl·pitch 가 예상대로 움직이는지 점검
"""
import argparse
import os
from soma_flow.paths import SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import os
CTL_DIR = os.path.join(SOMA_DATA_ROOT, r"v6_ctl")
CTL = os.path.join(CTL_DIR, "ctl.npz")
KEYS = ["pitch", "pitch_var", "jitter", "hnr", "vtl", "f1", "f2", "bright", "tilt", "breathy", "nasal", "dynamic"]
NC = len(KEYS)
C_SOUND = 35000.0
_HZ = None


def hz():
    global _HZ
    if _HZ is None:
        import librosa
        _HZ = librosa.mel_frequencies(130, fmin=0, fmax=22050)[1:-1]
    return _HZ


def _lin(Pm, grid):
    """멜 파워 (n,128) → 선형 주파수 격자 파워 (n,len(grid))"""
    H = hz()
    return np.stack([np.interp(grid, H, p) for p in Pm])


def _levinson(r, order):
    a = np.zeros(order + 1); a[0] = 1.0; e = r[0]
    for i in range(1, order + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / max(e, 1e-12)
        a[1:i + 1] = a[1:i + 1] + k * np.concatenate([a[i - 1:0:-1], [1.0]])
        e *= (1 - k * k)
    return a


def formants(Pm, f0=None, fmax=5500.0):
    """멜 파워 프레임들 → 프레임별 [F1..F4].
    배음 줄무늬를 포먼트로 오인하지 않게: 선형 격자 로그 스펙트럼 → 켑스트럼 리프터(그 프레임 f0 주기의 60% 아래만 남김)
    → 매끄러운 포락선에서 봉우리 찾기(포물선 보간)."""
    grid = np.linspace(0, fmax, 512)
    S = np.log(_lin(Pm, grid) + 1e-10)
    out = []
    for i, s in enumerate(S):
        c = np.fft.irfft(np.concatenate([s, s[-2:0:-1]]))
        f = 250.0 if f0 is None else max(float(f0[i]), 80.0)
        q = 1.0 / f                                   # 배음 간격의 켑스트럼 위치(초)
        dt = 1.0 / (2 * fmax)                         # 켑스트럼 한 칸 = 1/(2·fmax) 초
        L = max(4, int(0.6 * q / dt))
        c[L:len(c) - L + 1] = 0
        env = np.fft.rfft(c).real[: len(grid)]
        pk = [j for j in range(1, len(env) - 1) if env[j] > env[j - 1] and env[j] >= env[j + 1] and 200 < grid[j] < 5000]
        fr = []
        for j in pk:
            a, b, cc = env[j - 1], env[j], env[j + 1]
            off = 0.5 * (a - cc) / (a - 2 * b + cc + 1e-12)
            fr.append(grid[j] + off * (grid[1] - grid[0]))
        if len(fr) >= 4:
            out.append(fr[:4])
    return np.array(out)


REF_ENV = os.path.join(CTL_DIR, "ref_env.npy")
REF_VTL = 15.5          # 기준 포락선(성인 여성 스튜디오 화자 중앙)을 이 길이로 둔다
_REF = None


def smooth_env(Mv, f0v):
    """유성 프레임 멜(log) → 배음 줄무늬를 지운 평균 로그 포락선 (멜 격자)"""
    grid = np.linspace(0, 8000, 640)
    H = hz()
    E = []
    for m, f in zip(Mv, f0v):
        s = np.interp(grid, H, m)
        c = np.fft.irfft(np.concatenate([s, s[-2:0:-1]]))
        L = max(4, int(0.6 / max(f, 80.0) * 2 * 8000))
        c[L:len(c) - L + 1] = 0
        E.append(np.fft.rfft(c).real[: len(grid)])
    return grid, np.mean(E, 0)


def ref_env():
    global _REF
    if _REF is None:
        if not os.path.exists(REF_ENV):
            from soma_flow.training.legacy_train_v2 import ROOT
            rows = [json.loads(l) for _, l in zip(range(4000), open(os.path.join(ROOT, "manifest.jsonl"), encoding="utf-8"))]
            rng = np.random.default_rng(0); envs = []
            for r in rng.choice(rows, 300, replace=False):
                d = np.load(r["path"]); f = d["f0"].astype(np.float64); v = f > 1
                if v.sum() > 30:
                    envs.append(smooth_env(d["mel"].astype(np.float64)[:len(f)][v][::3], f[v][::3])[1])
            os.makedirs(CTL_DIR, exist_ok=True); np.save(REF_ENV, np.median(envs, 0))
        _REF = np.load(REF_ENV)
    return _REF


def size_alpha(grid, env):
    """env 가 기준 포락선을 주파수축으로 α 배 늘인 것과 가장 닮은 α (700–6500 Hz). α>1 = 포먼트 높음 = 작은 몸"""
    ref = ref_env()
    m = (grid >= 700) & (grid <= 6500)
    best, ba = -9.0, 1.0
    for a in np.exp(np.linspace(np.log(0.65), np.log(1.6), 120)):
        w = np.interp(grid[m] / a, grid, ref)
        x, y = env[m] - env[m].mean(), w - w.mean()
        c = float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-12))
        if c > best:
            best, ba = c, a
    return ba


def hnr_frames(Pm, f0):
    grid = np.arange(0, 1600, 5.0)
    S = _lin(Pm, grid)
    vals = []
    for s, f in zip(S, f0):
        if f < 70 or f > 700:
            continue
        ks = np.arange(1, int(1500 // f) + 1)
        if len(ks) < 2:
            continue
        hmask = np.zeros_like(grid, bool); nmask = np.zeros_like(grid, bool)
        for k in ks:
            hmask |= np.abs(grid - k * f) < f * 0.12
            nmask |= np.abs(grid - (k + 0.5) * f) < f * 0.12
        h, n = s[hmask].mean(), s[nmask].mean()
        vals.append(10 * np.log10(h / (n + 1e-12) + 1e-12))
    return np.array(vals)


def clip_ctl(mel, f0, max_frames=80, rng=None):
    """mel (F,128) 자연로그 멜, f0 (F,) → 조절값 (NC,) 또는 None"""
    rng = rng or np.random.default_rng(0)
    n = min(len(mel), len(f0))
    m, f = mel[:n].astype(np.float64), f0[:n].astype(np.float64)
    v = f > 1
    if v.sum() < 15:
        return None
    H = hz()
    Mv, fv = m[v], f[v]
    P = np.exp(Mv)
    lf = np.log(fv); st = 12 * np.log2(fv)
    both = v[1:] & v[:-1]
    d = np.abs(np.diff(12 * np.log2(np.maximum(f, 1))))[both]
    d = d[d < 2] * 100
    idx = np.arange(len(P))
    if len(idx) > max_frames:
        idx = np.sort(rng.choice(idx, max_frames, replace=False))
    F = formants(P[idx], fv[idx])
    if len(F) < 5:
        return None
    Fm = np.median(F, 0)
    g_, env_ = smooth_env(Mv[idx], fv[idx])
    vtl = REF_VTL / size_alpha(g_, env_)
    hn = hnr_frames(P[idx], fv[idx])
    env = Mv.mean(0)
    band = lambda lo, hi: (H >= lo) & (H < hi)
    sub = P[:, band(2000, 6000)]
    e = np.log(np.exp(m[v]).sum(1) + 1e-9) * 10 / np.log(10)
    return np.array([
        np.median(lf), np.percentile(st, 90) - np.percentile(st, 10), np.median(d) if len(d) else 0.0,
        np.median(hn) if len(hn) else 0.0, vtl, Fm[0], Fm[1],
        np.median((P * H).sum(1) / P.sum(1)) / 1000,
        (env[band(4000, 7500)].mean() - env[band(0, 1000)].mean()) * 10 / np.log(10),
        np.median(np.exp(np.log(sub + 1e-12).mean(1)) / (sub.mean(1) + 1e-12)),
        (env[band(250, 450)].mean() - env[band(600, 1200)].mean()) * 10 / np.log(10),
        np.std(e)], np.float32)


def _one(path):
    try:
        d = np.load(path)
        c = clip_ctl(d["mel"], d["f0"])
        return path, (None if c is None or not np.all(np.isfinite(c)) else c)
    except Exception:
        return path, None


def manifests():
    from soma_flow.training.legacy_train_v2 import ROOT
    from soma_flow.data.audio_spec import COLLOQ_DIR as KS, MULTI_DIR as V5
    return [os.path.join(d, "manifest.jsonl") for d in (ROOT, V5, KS, os.path.join(SOMA_DATA_ROOT, r"v6_mel"), os.path.join(SOMA_DATA_ROOT, r"v6_mel\aug"), os.path.join(SOMA_DATA_ROOT, r"v6_mel\aug_low"), os.path.join(SOMA_DATA_ROOT, r"v6_mel\stream"))]


def load():
    """{npz 경로: 조절값}, (평균, 표준편차)"""
    if not os.path.exists(CTL):
        return {}, None
    d = np.load(CTL, allow_pickle=False)
    tab = dict(zip(d["paths"].tolist(), d["vals"]))
    return tab, (d["mean"], d["std"])


def build(workers):
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(CTL_DIR, exist_ok=True)
    tab, _ = load()
    todo = []
    for mp in manifests():
        if not os.path.exists(mp):
            continue
        for l in open(mp, encoding="utf-8"):
            p = json.loads(l).get("path")
            if p and p not in tab:
                todo.append(p)
    todo = list(dict.fromkeys(todo))
    print(f"조절값 측정: 새로 {len(todo)}개 (이미 {len(tab)}개)", flush=True)

    def save():
        ps = list(tab); V = np.stack([tab[p] for p in ps]).astype(np.float32)
        np.savez(CTL + ".tmp.npz", paths=np.array(ps), vals=V, mean=V.mean(0), std=V.std(0) + 1e-6)
        os.replace(CTL + ".tmp.npz", CTL)

    n = 0
    with ProcessPoolExecutor(workers) as ex:
        for p, c in ex.map(_one, todo, chunksize=64):
            n += 1
            if c is not None:
                tab[p] = c
            if n % 20000 == 0:
                save(); print(f"  {n}/{len(todo)}", flush=True)
    save()
    V = np.stack(list(tab.values()))
    print(f"끝: {len(tab)}개 → {CTL}", flush=True)
    for j, k in enumerate(KEYS):
        lo, md, hi = np.percentile(V[:, j], [1, 50, 99])
        print(f"  {k:9} 1%={lo:9.3f}  중앙={md:9.3f}  99%={hi:9.3f}", flush=True)


def test():
    """증강 배율 k 마다 vtl 은 1/k 로 짧아지고 pitch 는 k 배여야 한다."""
    mp = os.path.join(SOMA_DATA_ROOT, r"v6_mel\aug\manifest.jsonl")
    rows = [json.loads(l) for l in open(mp, encoding="utf-8")][:3000]
    by = {}
    for r in rows:
        _, c = _one(r["path"])
        if c is not None:
            by.setdefault(r["k"], []).append(c)
    for k, cs in sorted(by.items()):
        C = np.stack(cs)
        print(f"k={k}: n={len(C)}  음높이 {np.exp(np.median(C[:, 0])):.0f} Hz  성도 {np.median(C[:, 4]):.2f} cm  "
              f"HNR {np.median(C[:, 3]):.1f} dB  F1 {np.median(C[:, 5]):.0f}  F2 {np.median(C[:, 6]):.0f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "test"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    build(a.workers) if a.cmd == "build" else test()
