"""사람 음성과 소마 엔진 출력에서 '똑같은 방식으로' 뽑는 조음 특징 (프레임 = 256 샘플 @ 44.1kHz ≈ 5.8ms).

  cep[0:30]  매끈한 스펙트럼 포락선(로그 멜 → DCT → 낮은 차수만) = 성도 모양·크기. 배음 줄무늬는 지워진다.
             → 엔진 성대의 버즈 질감은 넘어오지 않고, 소마 몸의 공명(음색·발음)만 넘어온다.
  lf0        로그 음높이(무성 구간은 앞뒤 보간)
  vuv        유성(1)/무성(0)
  flat_mid   1.5~5kHz 스펙트럼 평탄도(로그) — 숨소리·마찰 잡음 정도
  flat_hi    5~16kHz 스펙트럼 평탄도(로그) — ㅅ·ㅎ 같은 고역 잡음
총 34차원. 음높이(lf0, vuv)는 pyworld(DIO+StoneMask)로, 나머지는 GPU 로 계산한다."""
import numpy as np
import torch
import torchaudio

SR = 44100
HOP = 256
NFFT = 2048
NCEP = 30
DIM = NCEP + 4
FRAME_MS = HOP / SR * 1000

_cache = {}


def _mats(dev):
    k = str(dev)
    if k not in _cache:
        mel = torchaudio.functional.melscale_fbanks(NFFT // 2 + 1, 40, 16000, 80, SR, norm="slaney", mel_scale="slaney").to(dev)
        n = torch.arange(80, dtype=torch.float32, device=dev)
        dct = torch.cos(np.pi / 80 * (n[None, :] + .5) * torch.arange(NCEP, device=dev)[:, None]) * (2 / 80) ** .5
        dct[0] /= 2 ** .5
        f = torch.fft.rfftfreq(NFFT, 1 / SR).to(dev)
        _cache[k] = (mel, dct, (f >= 1500) & (f < 5000), (f >= 5000) & (f < 16000), torch.hann_window(NFFT, device=dev))
    return _cache[k]


def spectral(x):
    """x: (B, T) float, T 는 HOP 의 배수 → (B, NCEP+2, T//HOP)"""
    mel, dct, mid, hi, win = _mats(x.device)
    S = torch.stft(x, NFFT, HOP, NFFT, win, center=True, return_complex=True).abs().pow(2)[..., :x.shape[-1] // HOP]
    lm = torch.log(torch.einsum("fm,bft->bmt", mel, S) + 1e-7)
    cep = torch.einsum("cm,bmt->bct", dct, lm)
    S = S + 1e-9

    def flat(m):
        s = S[:, m]
        return (torch.log(s).mean(1) - torch.log(s.mean(1))).unsqueeze(1)
    return torch.cat([cep, flat(mid), flat(hi)], 1)


def f0_track(y, sr=SR, floor=70.0, ceil=1100.0):
    """→ f0 (프레임, Hz, 무성=0). 길이는 len(y)//HOP 에 맞춘다."""
    import pyworld as pw
    x = y.astype(np.float64)
    if sr != 16000:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()
    f0, t = pw.dio(x, 16000, f0_floor=floor, f0_ceil=ceil, frame_period=FRAME_MS)
    f0 = pw.stonemask(x, f0, t, 16000)
    n = len(y) * SR // sr // HOP
    out = np.zeros(n, np.float32)
    m = min(n, len(f0))
    out[:m] = f0[:m]
    return out


def pitch_feats(f0):
    """f0: (B, F) Hz 텐서 → (B, 2, F) [lf0(보간), vuv]"""
    vuv = (f0 > 1).float()
    lf = torch.where(vuv > 0, torch.log(f0.clamp(min=1)), torch.zeros_like(f0))
    out = lf.clone()
    for b in range(f0.shape[0]):                      # 무성 구간은 앞뒤 유성 값을 선형 보간
        v = vuv[b] > 0
        if v.any():
            idx = torch.arange(f0.shape[1], device=f0.device, dtype=torch.float32)
            xi, yi = idx[v], lf[b][v]
            pos = torch.searchsorted(xi, idx).clamp(1, max(1, len(xi) - 1))
            if len(xi) == 1:
                out[b] = yi[0]
            else:
                x0, x1, y0, y1 = xi[pos - 1], xi[pos], yi[pos - 1], yi[pos]
                w = ((idx - x0) / (x1 - x0).clamp(min=1e-6)).clamp(0, 1)
                out[b] = y0 + (y1 - y0) * w
        else:
            out[b] = np.log(200.0)
    return torch.stack([out, vuv], 1)


def assemble(x, f0):
    """x: (B,T) 파형, f0: (B,F) Hz → (B, DIM, F)"""
    s = spectral(x)
    F = min(s.shape[-1], f0.shape[-1])
    p = pitch_feats(f0[:, :F])
    return torch.cat([s[..., :F][:, :NCEP], p, s[..., :F][:, NCEP:]], 1)
