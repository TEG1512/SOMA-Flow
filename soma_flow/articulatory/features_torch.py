"""soma_flow.articulatory.features.frames 의 GPU 버전(같은 계산을 프레임 묶음으로, float64). 결과는 CPU 판과 같아야 한다(check 로 확인).
CPU 추출(앞에서부터)과 동시에 뒤에서부터 처리 — 이미 있는 파일은 건너뛰므로 서로 겹치지 않는다.
사용: python -m soma_flow.articulatory.features_torch check [--n 60] · run [--dev cuda:0]"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from soma_flow.articulatory import features as A

_C = {}


def _consts(dev):
    if dev not in _C:
        B, f = A._inv_basis()
        f = f.astype(np.float64)
        lpcm = f <= 5512.5
        m = (f > 500) & (f < 5000)
        x = np.log2(f[m])
        _C[dev] = dict(B=torch.tensor(B, dtype=torch.float64, device=dev), f=f, lpcm=torch.tensor(lpcm, device=dev),
                       fs=2 * f[lpcm][-1], df=f[1], m=torch.tensor(m, device=dev),
                       xc=torch.tensor(x - x.mean(), device=dev), nas1=torch.tensor((f > 200) & (f < 350), device=dev),
                       nas2=torch.tensor((f > 450) & (f < 900), device=dev))
    return _C[dev]


@torch.no_grad()
def frames(mel, f0, dev="cuda:0"):
    c = _consts(dev)
    mel = np.asarray(mel, np.float32); f0 = np.asarray(f0, np.float32)[:len(mel)]
    T = min(len(mel), len(f0)); mel, f0n = mel[:T], f0[:T]
    out = np.zeros((T, A.NA), np.float32)
    B32, _ = A._inv_basis()
    S32 = np.maximum(np.exp(mel) @ B32.T, 1e-7)                 # 원본과 같은 float32 단계
    S = torch.tensor(S32.astype(np.float64), device=dev)
    L = torch.tensor((20 * np.log10(S32)).astype(np.float64), device=dev)
    e = 10 * np.log10((np.exp(mel) ** 2).mean(1) + 1e-12)
    out[:, 8] = e - e.max()
    v = f0n > 50
    out[:, 9] = v
    if not v.any():
        return out
    idx = np.nonzero(v)[0]
    It = torch.tensor(idx, device=dev)
    Lv, Sv = L[It], S[It]
    F0 = torch.tensor(f0n[idx].astype(np.float64), device=dev)
    N = len(idx)
    Cc = torch.fft.irfft(Lv, dim=1)
    lift = torch.zeros(Cc.shape[1], dtype=torch.float64, device=dev); lift[:30] = 1; lift[-29:] = 1
    Env = torch.fft.rfft(Cc * lift, dim=1).real[:, :Lv.shape[1]]
    # LPC 12차 (Levinson, 묶음)
    r = torch.fft.irfft(Sv[:, c["lpcm"]] ** 2, dim=1)[:, :13]
    p = 12
    a = torch.zeros(N, p + 1, dtype=torch.float64, device=dev); a[:, 0] = 1
    err = r[:, 0].clone(); ok = r[:, 0] > 0
    for i in range(1, p + 1):
        k = -(r[:, i] + (a[:, 1:i] * r[:, 1:i].flip(1)).sum(1)) / torch.where(err == 0, torch.ones_like(err), err)
        a[:, 1:i + 1] = a[:, 1:i + 1] + k[:, None] * a[:, :i].flip(1)
        err = err * (1 - k * k)
        ok &= err > 0
    a = torch.where(ok[:, None], a, torch.zeros_like(a)); a[:, 0] = 1
    comp = torch.zeros(N, p, p, dtype=torch.float64, device=dev)
    comp[:, 0, :] = -a[:, 1:]
    comp[:, 1:, :-1] = torch.eye(p - 1, dtype=torch.float64, device=dev)
    z = torch.linalg.eigvals(comp)
    fr = torch.angle(z) * c["fs"] / (2 * np.pi); bw = -torch.log(torch.abs(z)) * c["fs"] / np.pi
    good = (z.imag > 0) & (fr > 90) & (bw < 500) & ok[:, None]
    frs = torch.sort(torch.where(good, fr, torch.full_like(fr, np.inf)), 1).values
    cnt = good.sum(1)
    fm = frs[:, :4]
    lo = (cnt >= 3) & (fm[:, 0] < 1.4 * F0)
    shift = lo & (cnt >= 4) & (fm[:, 1] >= 1.4 * F0)
    fmS = torch.where(shift[:, None], frs[:, 1:4], fm[:, :3])
    cntS = torch.where(shift, cnt - 1, torch.where(lo, torch.zeros_like(cnt), cnt))
    has = cntS >= 3
    fm3 = torch.where(has[:, None], fmS, torch.ones_like(fmS))
    ii = torch.arange(1, 4, dtype=torch.float64, device=dev)
    fd = ((2 * ii - 1) * fm3).sum(1) / ((2 * ii - 1) ** 2).sum() * 2
    vtl = torch.clamp(35000 / (2 * fd), 8, 24)
    # H1−H2
    df = c["df"]; nb = Lv.shape[1]
    hs = []
    for kk in (1, 2):
        j = torch.round(F0 * kk / df).long(); w = torch.clamp((F0 * .15 / df).long(), min=1)
        W = int(w.max()); off = torch.arange(-W, W + 1, device=dev)
        pos = j[:, None] + off[None]
        msk = (off[None].abs() <= w[:, None]) & (pos >= 0) & (pos < nb)
        vals = torch.gather(Lv, 1, pos.clamp(0, nb - 1)).masked_fill(~msk, -np.inf).max(1).values
        hs.append(vals - torch.gather(Env, 1, j.clamp(max=nb - 1)[:, None])[:, 0])
    f1inv = (cntS >= 1) & (fmS[:, 0] < 2.2 * F0)
    h1h2 = torch.where(f1inv, torch.zeros_like(hs[0]), hs[0] - hs[1])
    # 기울기
    y = Env[:, c["m"]]
    tilt = ((y - y.mean(1, keepdim=True)) * c["xc"]).sum(1) / (c["xc"] ** 2).sum()
    # 숨 섞임
    k0 = torch.clamp(torch.floor(1000 / F0), min=2); k1 = torch.floor(4000 / F0)
    K = torch.arange(0, 80, dtype=torch.float64, device=dev)
    ks = k0[:, None] + K[None]; km = ks < k1[:, None]
    pi_ = torch.round(ks * F0[:, None] / df).long().clamp(0, nb - 1)
    vi_ = torch.round((ks + .5) * F0[:, None] / df).long().clamp(0, nb - 1)
    n = km.sum(1).clamp(min=1)
    pk = (torch.gather(Lv, 1, pi_) * km).sum(1) / n; vl = (torch.gather(Lv, 1, vi_) * km).sum(1) / n
    aper = torch.where(km.sum(1) > 2, -(pk - vl), torch.zeros_like(pk))
    nas = Env[:, c["nas1"]].mean(1) - Env[:, c["nas2"]].mean(1)
    R = torch.stack([torch.where(has, vtl, torch.zeros_like(vtl)), *[torch.where(has, torch.log(fm3[:, q]), torch.zeros_like(vtl)) for q in range(3)],
                     h1h2, tilt, aper, nas], 1).cpu().numpy()
    out[idx, :8] = R
    return out


def _paths():
    return A.all_paths()


def cmd_check(a):
    import random
    ps = _paths(); random.seed(3)
    worst = 0; tc = tg = 0
    for p in random.sample(ps, a.n):
        d = np.load(p); m, f = d["mel"].astype(np.float32), d["f0"].astype(np.float32)
        t = time.time(); x = A.frames(m, f); tc += time.time() - t
        t = time.time(); y = frames(m, f, a.dev); torch.cuda.synchronize(); tg += time.time() - t
        diff = np.abs(x - y)
        bad = float((diff > 1e-3 * (1 + np.abs(x))).mean())
        worst = max(worst, bad)
    print(f"다른 값 비율(최악 클립) {worst:.5f} · CPU {tc / a.n * 1000:.1f}ms · GPU {tg / a.n * 1000:.1f}ms", flush=True)
    sys.exit(0 if worst < 0.005 else 1)


def cmd_run(a):
    from concurrent.futures import ThreadPoolExecutor
    ps = [p for p in _paths()[::-1] if not os.path.exists(A.path_of(p))]
    print(f"GPU 추출(뒤에서부터) 남은 {len(ps)}", flush=True)

    def ld(p):
        try:
            d = np.load(p); return p, d["mel"].astype(np.float32), d["f0"].astype(np.float32)
        except Exception:
            return p, None, None
    t0 = time.time(); n = 0
    with ThreadPoolExecutor(6) as ex:
        for p, m, f in ex.map(ld, ps):
            q = A.path_of(p)
            if m is None or os.path.exists(q):
                continue
            o = frames(m, f, a.dev)
            os.makedirs(os.path.dirname(q), exist_ok=True)
            np.save(q + ".tmp.npy", o.astype(np.float16)); os.replace(q + ".tmp.npy", q)
            n += 1
            if n % 5000 == 0:
                print(f"  {n} · 분당 {n / (time.time() - t0) * 60:.0f}", flush=True)
    print(f"GPU 추출 끝 {n}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run"])
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    dict(check=cmd_check, run=cmd_run)[a.cmd](a)
