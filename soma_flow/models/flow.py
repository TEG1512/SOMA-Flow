"""Flow matching 디코더: 말하는 법 모델(Speaker2, 얼려 둠)이 낸 '뭉개진 멜'을 조건으로, 잡음에서 선명한 멜을 그려 낸다.

왜 필요한가
  Speaker2 의 디코더는 멜을 L1 회귀로 예측한다 → 가능한 여러 소리의 '평균'이 나와 질감이 뭉개지고,
  BigVGAN 이 그 흐린 멜을 소리로 바꾸면 지지직·먹먹함이 생긴다(UTMOS 2 안팎에서 정체).
  Flow matching(조건부 OT 경로)은 평균이 아니라 '진짜 멜들의 분포'에서 하나를 뽑으므로 숨소리·배음 질감이 살아난다.

구조 (약 7,500만 파라미터)
  입력: x_t(128, 현재 잡음 섞인 멜) + μ(128, Speaker2 디코더 출력) → 512
        + Speaker2 프레임 표현(256→512) + 위치
  조건: 시간 t(사인 임베딩→MLP) + 몸·감정·말투 벡터 g(256→512) → 각 블록의 AdaLN(크기·이동·게이트)
  본체: pre-LN 트랜스포머 블록 12개(어텐션 8헤드 + 합성곱 FFN 커널 3)
  출력: 속도장 v(x_t, t) 128차원 (마지막 층 0 초기화)
학습: x0~N(0,I), x_t=(1-(1-σ)t)x0 + t·x1, 목표 u = x1-(1-σ)x0, 마스크 MSE.
추론: 오일러 적분 N단계(기본 16), 시작 잡음 온도 0.667."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from soma_flow.models.legacy_tts import sinus

NMEL, DH, DG = 128, 256, 256
SIGMA = 1e-4


def t_embed(t, d):
    half = d // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * 1000 * f[None]
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class Block(nn.Module):
    def __init__(self, d, heads=8, p=.05):
        super().__init__()
        self.n1 = nn.LayerNorm(d, elementwise_affine=False)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False)
        self.att = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.c1 = nn.Conv1d(d, d * 4, 3, padding=1)
        self.c2 = nn.Conv1d(d * 4, d, 1)
        self.ada = nn.Linear(d, d * 6)
        nn.init.zeros_(self.ada.weight); nn.init.zeros_(self.ada.bias)

    def forward(self, x, c, pad, mod=None):
        m = self.ada(F.silu(c))
        if mod is not None:                       # 노래 전용 몸 변조(0 에서 시작) — 말하기는 None 이라 그대로
            m = m + mod
        s1, b1, g1, s2, b2, g2 = m[:, None].chunk(6, -1)
        y = self.n1(x) * (1 + s1) + b1
        a, _ = self.att(y, y, y, key_padding_mask=pad, need_weights=False)
        x = (x + g1 * a).masked_fill(pad[..., None], 0)
        y = (self.n2(x) * (1 + s2) + b2).masked_fill(pad[..., None], 0)
        y = self.c2(F.gelu(self.c1(y.transpose(1, 2)))).transpose(1, 2)
        return (x + g2 * y).masked_fill(pad[..., None], 0)


class FlowDecoder(nn.Module):
    def __init__(self, d=512, layers=12, heads=8):
        super().__init__()
        self.d = d
        self.inp = nn.Linear(NMEL * 2, d)
        self.hid = nn.Linear(DH, d)
        self.temb = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.gemb = nn.Linear(DG, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, NMEL)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, xt, t, mu, h, g, pad):
        """xt, mu: (B,T,128) · h: (B,T,256) · g: (B,256) · t: (B,) · pad: (B,T) True=패딩 → (B,T,128)"""
        x = self.inp(torch.cat([xt, mu], -1)) + self.hid(h) + sinus(xt.shape[1], self.d, xt.device).to(xt.dtype)
        x = x.masked_fill(pad[..., None], 0)
        c = self.temb(t_embed(t, self.d).to(x.dtype)) + self.gemb(g)
        for b in self.blocks:
            x = b(x, c, pad)
        return self.out(self.norm(x)).masked_fill(pad[..., None], 0)

    def loss(self, x1, mu, h, g, pad):
        B = x1.shape[0]
        t = torch.rand(B, device=x1.device)
        x0 = torch.randn_like(x1)
        tt = t[:, None, None]
        xt = (1 - (1 - SIGMA) * tt) * x0 + tt * x1
        u = x1 - (1 - SIGMA) * x0
        v = self(xt, t, mu, h, g, pad)
        m = (~pad)[..., None].float()
        return (((v.float() - u.float()) ** 2) * m).sum() / (m.sum() * NMEL)

    @torch.no_grad()
    def sample(self, mu, h, g, pad, steps=16, temp=0.667):
        x = torch.randn_like(mu) * temp
        ts = torch.linspace(0, 1, steps + 1, device=mu.device)
        for i in range(steps):
            t = ts[i].expand(mu.shape[0])
            x = x + (ts[i + 1] - ts[i]) * self(x, t, mu, h, g, pad)
        return x.masked_fill(pad[..., None], 0)


# ── Speaker2(얼려 둔 말하는 법 모델)에서 조건 꺼내기 ────────────────
@torch.no_grad()
def base_teacher(M, ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style):
    """학습용: 정답 정렬(MAS)·정답 억양으로 Speaker2 를 돌려 프레임 조건을 만든다 → (μ, h, g, pad) 길이 = 정답 멜"""
    from soma_flow.models.acoustic import NMEL as _N, mas
    g = M.cond(bv, emo, inten, style)
    hh, pad = M.encode(ids, pos, g)
    mu0 = M.prior(hh).float(); xf = x.float()
    logp = -0.5 * ((xf ** 2).sum(-1)[:, None, :] - 2 * torch.einsum("bnd,btd->bnt", mu0, xf) + (mu0 ** 2).sum(-1)[..., None]) / _N
    logp = logp.masked_fill(~((~pad)[..., None] & (~fpad)[:, None, :]), -1e4)
    path = mas(logp, nx, ny)
    dur = path.sum(2).long()
    d = dur.float().clamp(min=1)
    pt = torch.einsum("bnt,bt->bn", path, pz) / d
    et = torch.einsum("bnt,bt->bn", path, xf.mean(-1)) / d
    hv, _, _ = M.variance(hh, pad, g, pt, et)
    xe, pad2, inp = M.expand(hv, dur)
    _, y2 = M.decode(xe, pad2, inp, g)
    T = x.shape[1]
    def fit(a):
        if a.shape[1] >= T:
            return a[:, :T]
        return F.pad(a, (0, 0, 0, T - a.shape[1]))
    return fit(y2.float()), fit(xe.float()), g.float()


@torch.no_grad()
def base_infer(M, ids, pos, b, e, it, st, speed=1.0, p_shift=0., p_scale=1., e_shift=0.):
    """추론용: 예측한 길이·억양으로 Speaker2 를 돌린다 → (μ, h, g, pad)"""
    g = M.cond(b, e, it, st)
    h, pad = M.encode(ids, pos, g)
    ld = M.dur(h + g[:, None], pad)[..., 0]
    dur = torch.clamp(torch.round(torch.expm1(ld.float()) / speed), min=1).long().masked_fill(pad, 0)
    h, _, _ = M.variance(h, pad, g, None, None, p_shift, p_scale, e_shift)
    xe, fpad, inp = M.expand(h, dur)
    _, y2 = M.decode(xe, fpad, inp, g)
    return y2.float(), xe.float(), g.float(), fpad
