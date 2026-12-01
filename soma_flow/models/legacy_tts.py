"""소마의 '말하는 법': 발음 기호 → 34차원 조음 특징(보코더 입력) 모델.

구조 (FastSpeech2 + Glow-TTS 식 단조 정렬 탐색)
  음소 임베딩 + 운율 위치(강세구·문장 내 위치, 문장 끝 종류) + 몸 벡터 + 감정
   → 인코더(FFT 블록 ×6)
   → [학습] MAS 로 음소↔프레임 정렬을 스스로 찾음 / [추론] 길이 예측기
   → 음소별 음높이·세기 예측기(예측값을 다시 임베딩해 더함 = 억양을 명시적으로 조절)
   → 프레임 확장 + 음소 안 위치
   → 디코더(FFT 블록 ×6) → 34차원 → 포스트넷(잔차)
음색은 '몸 벡터'(유성 구간 특징 평균·표준편차 68차원)로만 정해진다. 화자 번호는 쓰지 않는다."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit, prange

from soma_flow.text.korean import KIND, SYMS
from soma_flow.models.legacy_features import DIM

D = 256
BODY = DIM * 2
N_EMO = 8                          # 0 중립 · 1 기쁨 · 2 슬픔 · 3 화남 · 4 놀람 · 5 두려움 · 6 혐오 · 7 귀여움/애교 (데이터 오면 채움)


@njit(nogil=True, parallel=True, cache=True)
def _mas(logp, nx, ny):
    """logp: (B, N, T) → 경로 (B, N, T) 0/1. 단조·연속 정렬 중 우도 최대."""
    B = logp.shape[0]
    path = np.zeros(logp.shape, np.int32)
    for b in prange(B):
        N, T = nx[b], ny[b]
        v = np.full((N, T), -1e9)
        for t in range(T):
            for n in range(max(0, N - (T - t)), min(N, t + 1)):
                if t == 0:
                    cur = 0.0 if n == 0 else -1e9
                else:
                    stay = v[n, t - 1]
                    move = v[n - 1, t - 1] if n > 0 else -1e9
                    cur = stay if stay > move else move
                v[n, t] = cur + logp[b, n, t]
        n = N - 1
        for t in range(T - 1, -1, -1):
            path[b, n, t] = 1
            if n > 0 and (n == t or v[n, t - 1] < v[n - 1, t - 1]):
                n -= 1
    return path


def mas(logp, nx, ny):
    p = _mas(logp.detach().float().cpu().numpy(), nx.cpu().numpy().astype(np.int64), ny.cpu().numpy().astype(np.int64))
    return torch.from_numpy(p).to(logp.device).float()


def sinus(n, d, dev):
    pos = torch.arange(n, device=dev, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=dev, dtype=torch.float32)
    a = pos / (10000 ** (i / d))
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class FFT(nn.Module):
    def __init__(self, d=D, heads=2, k=9, p=.1):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.c1, self.c2 = nn.Conv1d(d, d * 4, k, padding=k // 2), nn.Conv1d(d * 4, d, 1)
        self.drop = nn.Dropout(p)

    def forward(self, x, pad):                      # pad: (B,L) True=패딩
        a, _ = self.att(x, x, x, key_padding_mask=pad, need_weights=False)
        x = self.n1(x + self.drop(a)).masked_fill(pad[..., None], 0)
        y = self.c2(F.relu(self.c1(x.transpose(1, 2)))).transpose(1, 2)
        return self.n2(x + self.drop(y)).masked_fill(pad[..., None], 0)


class VarPred(nn.Module):
    def __init__(self, out=1, d=D, k=3, p=.5):
        super().__init__()
        self.c1, self.c2 = nn.Conv1d(d, d, k, padding=k // 2), nn.Conv1d(d, d, k, padding=k // 2)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.o = nn.Linear(d, out)
        self.drop = nn.Dropout(p)

    def forward(self, x, pad):
        x = self.drop(self.n1(F.relu(self.c1(x.transpose(1, 2))).transpose(1, 2)))
        x = self.drop(self.n2(F.relu(self.c2(x.transpose(1, 2))).transpose(1, 2)))
        return self.o(x).masked_fill(pad[..., None], 0)


class Speaker(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(SYMS), D, padding_idx=0)
        self.kind = nn.Embedding(5, D)
        self.pos = nn.Linear(2, D)
        self.end = nn.Embedding(3, D)
        self.body = nn.Sequential(nn.Linear(BODY, D), nn.ReLU(), nn.Linear(D, D))
        self.emo = nn.Embedding(N_EMO, D)
        self.enc = nn.ModuleList([FFT() for _ in range(6)])
        self.dec = nn.ModuleList([FFT() for _ in range(6)])
        self.prior = nn.Linear(D, DIM)
        self.dur = VarPred()
        self.pitch, self.energy = VarPred(), VarPred()
        self.pitch_e = nn.Conv1d(1, D, 9, padding=4)
        self.energy_e = nn.Conv1d(1, D, 9, padding=4)
        self.inpos = nn.Linear(2, D)
        self.cond_dec = nn.Linear(D, D)
        self.out = nn.Linear(D, DIM)
        self.post = nn.Sequential(*[m for i in range(5) for m in
                                    (nn.Conv1d(DIM if i == 0 else 256, 256 if i < 4 else DIM, 5, padding=2),
                                     nn.Tanh() if i < 4 else nn.Identity())])
        self.register_buffer("kinds", torch.tensor(KIND))

    def encode(self, ids, pos, body, emo):
        pad = ids == 0
        g = self.body(body) + self.emo(emo)                                   # (B,D) 몸 + 감정
        x = self.emb(ids) + self.kind(self.kinds[ids]) + self.pos(pos[..., :2]) + self.end(pos[..., 2].long())
        x = x * math.sqrt(D) / 4 + sinus(ids.shape[1], D, ids.device) + g[:, None]
        x = x.masked_fill(pad[..., None], 0)
        for l in self.enc:
            x = l(x, pad)
        return x, pad, g

    def variance(self, h, pad, g, pitch=None, energy=None, p_shift=0., p_scale=1., e_shift=0.):
        hp = h + g[:, None]
        pp, ep = self.pitch(hp, pad)[..., 0], self.energy(hp, pad)[..., 0]
        pv = pitch if pitch is not None else (pp * p_scale + p_shift)
        ev = energy if energy is not None else (ep + e_shift)
        h = h + self.pitch_e(pv[:, None]).transpose(1, 2) + self.energy_e(ev[:, None]).transpose(1, 2)
        return h.masked_fill(pad[..., None], 0), pp, ep

    @staticmethod
    def expand(h, dur):
        """h: (B,N,D), dur: (B,N) int → (B,T,D), 프레임 패딩, 음소 안 위치(2)"""
        B = h.shape[0]
        T = int(dur.sum(1).max().item())
        out = h.new_zeros(B, T, h.shape[2]); inp = h.new_zeros(B, T, 2); pad = torch.ones(B, T, dtype=torch.bool, device=h.device)
        for b in range(B):
            idx = torch.repeat_interleave(torch.arange(h.shape[1], device=h.device), dur[b])
            L = len(idx)
            out[b, :L] = h[b, idx]; pad[b, :L] = False
            d = dur[b][idx].float()
            start = torch.cumsum(dur[b], 0)[idx] - dur[b][idx]
            fr = (torch.arange(L, device=h.device) - start).float()
            inp[b, :L, 0] = fr / d.clamp(min=1); inp[b, :L, 1] = torch.log1p(d) / 4
        return out, pad, inp

    def decode(self, x, pad, inp, g):
        x = x + self.inpos(inp) + self.cond_dec(g)[:, None] + sinus(x.shape[1], D, x.device)
        x = x.masked_fill(pad[..., None], 0)
        for l in self.dec:
            x = l(x, pad)
        y = self.out(x)
        y2 = y + self.post(y.transpose(1, 2)).transpose(1, 2)
        return y.masked_fill(pad[..., None], 0), y2.masked_fill(pad[..., None], 0)

    @torch.no_grad()
    def infer(self, ids, pos, body, emo, speed=1.0, p_shift=0., p_scale=1., e_shift=0.):
        h, pad, g = self.encode(ids, pos, body, emo)
        ld = self.dur(h.detach() + g[:, None], pad)[..., 0]
        dur = torch.clamp(torch.round((torch.exp(ld) - 1) / speed), min=1).long().masked_fill(pad, 0)
        h, _, _ = self.variance(h, pad, g, None, None, p_shift, p_scale, e_shift)
        x, fpad, inp = self.expand(h, dur)
        _, y = self.decode(x, fpad, inp, g)
        return y, dur
