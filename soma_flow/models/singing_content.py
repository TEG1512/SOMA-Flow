"""노래 커버용 '발음 내용' 특징: Whisper large-v3-turbo 인코더(다국어) → PCA 256차원, 50프레임/초.

음색 새어 들어옴 줄이기(학습 데이터 만들 때만): 입력을 r 배 빠르기로 재생한 것처럼 바꿔(음높이·공명이 함께 r 배)
인코더에 넣고, 나온 특징을 원래 길이로 되돌린다 → 발음 내용은 같고 가수 고유의 공명 정보는 흐려진다.
음색은 커버 모델이 '몸 벡터'(소마)로만 정하게 된다."""
import os
import os
from soma_flow.paths import SING_CKPT_DIR, workdir

import numpy as np
import torch
import torch.nn.functional as F

HERE = workdir("singing")
PCA_PATH = os.path.join(SING_CKPT_DIR, "content_pca.npz")
NAME = "openai/whisper-large-v3-turbo"
DIM = 256
RATE = 50
_m = {}


def _load(dev):
    k = str(dev)
    if k not in _m:
        from transformers import WhisperFeatureExtractor, WhisperModel
        rtx = str(dev).startswith("cuda") and torch.cuda.get_device_capability(torch.device(dev))[0] >= 8
        enc = WhisperModel.from_pretrained(NAME, dtype=torch.float16 if rtx else torch.float32).encoder.to(dev).eval()
        _m[k] = (WhisperFeatureExtractor.from_pretrained(NAME), enc)
    return _m[k]


def perturb(y16, r):
    """r 배 빠르기 재생(음높이·공명 r 배, 길이 1/r)"""
    import torchaudio
    if abs(r - 1) < 1e-3:
        return y16
    return torchaudio.functional.resample(torch.from_numpy(np.asarray(y16, np.float32)), 16000, int(round(16000 / r))).numpy()


@torch.inference_mode()
def encode(waves16, dev, rates=None):
    """waves16: [np.float32 16kHz] (각 30초 이하) → [(T50, 1280) float16 numpy], rates: 길이 되돌릴 배율(perturb 의 r)"""
    fe, enc = _load(dev)
    out = []
    for i in range(0, len(waves16), 8):
        chunk = waves16[i:i + 8]
        f = fe([np.asarray(w, np.float32)[:16000 * 30] for w in chunk], sampling_rate=16000, return_tensors="pt").input_features
        h = enc(f.to(dev, enc.dtype)).last_hidden_state.float()          # (B,1500,1280)
        for j, w in enumerate(chunk):
            n = max(1, int(np.ceil(min(len(w), 16000 * 30) / 320)))
            x = h[j, :n]
            r = (rates[i + j] if rates is not None else 1.0)
            if abs(r - 1) > 1e-3:                                          # 빨라진 만큼 늘려 원래 시간축으로
                x = F.interpolate(x.T[None], size=max(1, int(round(n * r))), mode="linear", align_corners=False)[0].T
            out.append(x.half().cpu().numpy())
    return out


def encode_long(y16, dev):
    """긴 보컬(커버할 때): 28초 창, 2초 겹침으로 이어 붙인다 → (T50, 1280)"""
    W, O = 16000 * 28, 16000 * 2
    if len(y16) <= W:
        return encode([y16], dev)[0]
    parts, st = [], 0
    while st < len(y16):
        parts.append(y16[st:st + W]); st += W - O
    feats = encode(parts, dev)
    o = O // 320
    res = [feats[0]]
    for f in feats[1:]:
        a = res[-1]
        w = np.linspace(0, 1, min(o, len(f), len(a)), dtype=np.float32)[:, None]
        k = len(w)
        res[-1] = a[:len(a) - k]
        res.append((a[len(a) - k:] * (1 - w) + f[:k] * w).astype(np.float16))
        res.append(f[k:])
    return np.concatenate(res)


def fit_pca(samples, path=PCA_PATH):
    X = torch.from_numpy(np.concatenate(samples).astype(np.float32))
    mu = X.mean(0)
    U, S, V = torch.pca_lowrank(X - mu, q=DIM, center=False, niter=4)
    W = V[:, :DIM]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ev = (S[:DIM] ** 2).sum() / ((X - mu) ** 2).sum()
    np.savez(path, mu=mu.numpy(), W=W.numpy(), explained=float(ev))
    return mu.numpy(), W.numpy(), float(ev)


_pca = {}


def project(x, path=PCA_PATH):
    if path not in _pca:
        d = np.load(path); _pca[path] = (d["mu"].astype(np.float32), d["W"].astype(np.float32))
    mu, W = _pca[path]
    return ((x.astype(np.float32) - mu) @ W).astype(np.float16)
