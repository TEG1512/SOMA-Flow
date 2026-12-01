"""Flow 디코더 v2: 프레임 단위 음높이 곡선 + 음소 경계 정보 + 무음 정리.

v1 에서 확인한 문제(스펙트로그램 비교)
  - 2kHz 위 배음이 흐려지고 배음 사이가 잡음으로 채워짐 → 거칠고 지직거림.
    원인: flow 디코더가 '프레임별 정확한 음높이'를 모름(음소 평균 음높이만 있음) → 높은 배음 위치를 못 맞춤.
  - 음절 사이 자음 폐쇄(검은 세로 틈)가 뭉개짐 → 사람 말과의 괴리감.
  - 말 끝·쉬는 구간에 사람보다 10~20dB 큰 고역 잡음.

구성
  PitchFlow (약 600만): 프레임 음높이 곡선 [절대 로그 f0(정규화), 유성/무성] 을 잡음에서 그려 낸다.
      조건 = 말하는 법 모델의 프레임 표현 h, 뭉개진 멜 μ, 몸·감정·말투 g, 음소 종류, 음소 안 위치.
      → 억양의 미세한 출렁임(사람다움)과 몸에 맞는 절대 높이를 함께 배운다.
  MelFlow (v1 과 같은 본체 + 새 조건): 음높이 곡선(합성곱으로 넣음), 음소 종류, 음소 안 위치(경계)를 추가로 받는다.
      새 조건 층은 0 으로 시작 → v1 가중치를 그대로 이어받아 처음엔 v1 과 똑같이 동작하고, 새 정보를 쓰는 법을 배운다.
학습 때 MelFlow 는 '정답 음높이 곡선'을, 추론 때는 PitchFlow 가 그린 곡선을 받는다."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from soma_flow.models.legacy_tts import sinus
from soma_flow.models.flow import SIGMA, Block, t_embed

NMEL, DH, DG = 128, 256, 256
LF0_MU, LF0_SD = 5.6, 0.35            # 절대 로그 f0 정규화(약 270Hz 중심)


def lf0_norm(f0_hz, vuv):
    """f0(Hz, 무성=0, 이미 보간됐으면 그대로) → 정규화 값"""
    return (torch.log(f0_hz.clamp(min=40)) - LF0_MU) / LF0_SD


class CondFlow(nn.Module):
    """공통 본체. xin = 그려 낼 채널 수, f0c = 음높이 곡선 조건을 받을지"""

    def __init__(self, xin, d, layers, heads, f0c=False):
        super().__init__()
        self.d, self.xin = d, xin
        self.inp = nn.Linear(xin + NMEL, d)
        self.hid = nn.Linear(DH, d)
        self.temb = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.gemb = nn.Linear(DG, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, xin)
        self.kind = nn.Embedding(5, d)
        self.inpos = nn.Linear(2, d)
        self.f0p = nn.Sequential(nn.Conv1d(2, d, 5, padding=2), nn.SiLU(), nn.Conv1d(d, d, 5, padding=2)) if f0c else None
        for m in [self.out, self.inpos] + ([self.f0p[2]] if f0c else []):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        nn.init.zeros_(self.kind.weight)

    def forward(self, xt, t, mu, h, g, pad, kind, inp, f0=None):
        x = self.inp(torch.cat([xt, mu], -1)) + self.hid(h) + self.kind(kind) + self.inpos(inp)
        if self.f0p is not None:
            x = x + self.f0p(f0.transpose(1, 2)).transpose(1, 2)
        x = (x + sinus(xt.shape[1], self.d, xt.device).to(x.dtype)).masked_fill(pad[..., None], 0)
        c = self.temb(t_embed(t, self.d).to(x.dtype)) + self.gemb(g)
        for b in self.blocks:
            x = b(x, c, pad)
        return self.out(self.norm(x)).masked_fill(pad[..., None], 0)

    def loss(self, x1, mu, h, g, pad, kind, inp, f0=None, band=None, return_x1=False):
        """return_x1: (손실, 한 번에 예측한 깨끗한 멜 x̂1, t) — 발음 심판·무음 손실을 x̂1 에 건다"""
        B = x1.shape[0]
        t = torch.rand(B, device=x1.device)
        x0 = torch.randn_like(x1)
        tt = t[:, None, None]
        xt = (1 - (1 - SIGMA) * tt) * x0 + tt * x1
        u = x1 - (1 - SIGMA) * x0
        v = self(xt, t, mu, h, g, pad, kind, inp, f0)
        m = (~pad)[..., None].float()
        if band:                                              # 16kHz 녹음: 아래 band 대역만 정답으로 쓴다
            l = ((((v.float() - u.float()) ** 2)[..., :band]) * m).sum() / (m.sum() * band)
        else:
            l = (((v.float() - u.float()) ** 2) * m).sum() / (m.sum() * x1.shape[-1])
        if not return_x1:
            return l
        x1h = xt.float() + (1 - tt) * v.float()             # 이 시점에서 예측한 깨끗한 멜(직선 경로 끝)
        return l, x1h, t

    @torch.no_grad()
    def sample(self, mu, h, g, pad, kind, inp, f0=None, steps=16, temp=0.667, shape=None):
        x = torch.randn(*(shape or mu.shape), device=mu.device, dtype=mu.dtype) * temp
        ts = torch.linspace(0, 1, steps + 1, device=mu.device)
        for i in range(steps):
            x = x + (ts[i + 1] - ts[i]) * self(x, ts[i].expand(mu.shape[0]), mu, h, g, pad, kind, inp, f0)
        return x.masked_fill(pad[..., None], 0)


class FlowPair(nn.Module):
    def __init__(self):
        super().__init__()
        self.pitch = CondFlow(2, 256, 6, 4, f0c=False)
        self.mel = CondFlow(NMEL, 512, 12, 8, f0c=True)

    def load_v1(self, sd):
        """v1 FlowDecoder 가중치를 MelFlow 로(이름이 같은 층만). 새 조건 층은 0 초기화 그대로."""
        missing, unexpected = self.mel.load_state_dict(sd, strict=False)
        return missing, unexpected

    @torch.no_grad()
    def sample(self, mu, h, g, pad, kind, inp, steps=16, temp=0.667, pitch_temp=0.5, pitch_range=1.0,
               register_hz=None, register_keep=1.0, register_max_st=2.5):
        B, T, _ = mu.shape
        pc = self.pitch.sample(mu, h, g, pad, kind, inp, steps=steps, temp=pitch_temp, shape=(B, T, 2))
        lf, vu = pc[..., 0], (pc[..., 1] > 0).float()
        w = vu * (~pad).float()
        c = (lf * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1)
        if pitch_range != 1.0:                  # 억양 폭: 문장 평균(유성) 기준으로 곡선을 넓힌다(사람 방송 말투 ≈ 3.6반음)
            lf = c + (lf - c) * pitch_range
        if register_hz:                         # 음역 고정: 감정이 바뀌어도 문장 평균 높이는 소마 음역 근처로(억양 모양은 그대로)
            ctr = (np.log(register_hz) - LF0_MU) / LF0_SD
            mx = register_max_st / 12 * np.log(2) / LF0_SD
            c2 = ctr + ((c - ctr) * register_keep).clamp(-mx, mx)
            lf = lf + (c2 - c)
        f0c = torch.stack([lf, vu * 2 - 1], -1)
        mel = self.mel.sample(mu, h, g, pad, kind, inp, f0c, steps=steps, temp=temp)
        f0_hz = torch.exp(lf * LF0_SD + LF0_MU) * vu
        return mel, f0_hz


def frame_kinds(M, ids, dur, T):
    B = ids.shape[0]
    out = torch.zeros(B, T, dtype=torch.long, device=ids.device)
    for b in range(B):
        k = torch.repeat_interleave(M.kinds[ids[b]], dur[b])[:T]
        out[b, :len(k)] = k
    return out


def _fit(a, T):
    return a[:, :T] if a.shape[1] >= T else F.pad(a, (0, 0, 0, T - a.shape[1]) if a.dim() == 3 else (0, T - a.shape[1]))


@torch.no_grad()
def base_teacher2(M, ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style, K=None):
    """학습용: 정답 정렬·정답 억양으로 Speaker2 를 돌려 (μ, h, g, 음소종류, 음소안위치) 를 정답 멜 길이로.
       K: 정렬에 쓸 아래 멜 대역 수(16kHz 녹음은 8kHz 위가 비어 있음). None 이면 전 대역."""
    from soma_flow.models.acoustic import NMEL as _N, mas
    K = K or _N
    g = M.cond(bv, emo, inten, style)
    hh, pad = M.encode(ids, pos, g)
    mu0 = M.prior(hh).float()[..., :K]; xf = x.float()[..., :K]
    logp = -0.5 * ((xf ** 2).sum(-1)[:, None, :] - 2 * torch.einsum("bnd,btd->bnt", mu0, xf) + (mu0 ** 2).sum(-1)[..., None]) / K
    logp = logp.masked_fill(~((~pad)[..., None] & (~fpad)[:, None, :]), -1e4)
    path = mas(logp, nx, ny)
    dur = path.sum(2).long()
    d = dur.float().clamp(min=1)
    pt = torch.einsum("bnt,bt->bn", path, pz) / d
    # 세기 정답은 전 대역 평균이라, 8kHz 위가 빈 녹음(K < 전 대역)이면 모델 예측 세기를 쓴다
    et = torch.einsum("bnt,bt->bn", path, xf.mean(-1)) / d if K == _N else None
    hv, _, _ = M.variance(hh, pad, g, pt, et)
    xe, pad2, inp = M.expand(hv, dur)
    _, y2 = M.decode(xe, pad2, inp, g)
    T = x.shape[1]
    return _fit(y2.float(), T), _fit(xe.float(), T), g.float(), frame_kinds(M, ids, dur, T), _fit(inp.float(), T)


DUR_MU, DUR_SD = 1.6, 0.75               # log1p(프레임 수) 정규화


class DurFlow(nn.Module):
    """음소 길이(리듬)를 flow 로 그린다 → 같은 문장도 말할 때마다 빠르기·쉼이 자연스럽게 달라진다.
       조건 = 말하는 법 모델의 음소 표현(인코더 출력), 음소 종류, 몸·감정·말투 g. 약 400만 파라미터."""

    def __init__(self, d=256, layers=4, heads=4):
        super().__init__()
        self.d = d
        self.inp = nn.Linear(1, d)
        self.hid = nn.Linear(DH, d)
        self.kind = nn.Embedding(5, d)
        self.temb = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.gemb = nn.Linear(DG, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, xt, t, h, g, pad, kind):
        x = self.inp(xt) + self.hid(h) + self.kind(kind) + sinus(xt.shape[1], self.d, xt.device).to(xt.dtype)
        x = x.masked_fill(pad[..., None], 0)
        c = self.temb(t_embed(t, self.d).to(x.dtype)) + self.gemb(g)
        for b in self.blocks:
            x = b(x, c, pad)
        return self.out(self.norm(x)).masked_fill(pad[..., None], 0)

    def loss(self, dur, h, g, pad, kind):
        x1 = ((torch.log1p(dur.float()) - DUR_MU) / DUR_SD)[..., None].masked_fill(pad[..., None], 0)
        t = torch.rand(x1.shape[0], device=x1.device); tt = t[:, None, None]
        x0 = torch.randn_like(x1)
        xt = (1 - (1 - SIGMA) * tt) * x0 + tt * x1
        v = self(xt, t, h, g, pad, kind)
        m = (~pad)[..., None].float()
        return (((v.float() - (x1 - (1 - SIGMA) * x0)) ** 2) * m).sum() / m.sum()

    @torch.no_grad()
    def sample(self, h, g, pad, kind, steps=10, temp=0.8):
        x = torch.randn(h.shape[0], h.shape[1], 1, device=h.device) * temp
        ts = torch.linspace(0, 1, steps + 1, device=h.device)
        for i in range(steps):
            x = x + (ts[i + 1] - ts[i]) * self(x, ts[i].expand(h.shape[0]), h, g, pad, kind)
        return torch.expm1(x[..., 0] * DUR_SD + DUR_MU).clamp(min=0)


LAST_DUR = None
MIN_FRAMES = None        # 예: {"Oㄹ": 3, "Oㄲ": 7} — None 이면 끔(기본)
# 쉼·문장 끝 바로 앞 받침의 최소 길이(프레임 11.6ms). 콧소리 받침은 길게 울려야 들린다. 빈 dict 면 끔.
CODA_END_MIN = {"ㅁ": 9, "ㄴ": 8, "ㅇ": 9, "ㄹ": 7, "*": 5}


@torch.no_grad()
def base_infer2(M, ids, pos, b, e, it, st, speed=1.0, p_shift=0., p_scale=1., e_shift=0., dur_flow=None, stretch=None,
                dur_temp=0.8):
    g = M.cond(b, e, it, st)
    h, pad = M.encode(ids, pos, g)
    if dur_flow is not None:                 # 확률적 리듬
        d = dur_flow.sample(h, g, pad, M.kinds[ids], temp=dur_temp)
    else:
        d = torch.expm1(M.dur(h + g[:, None], pad)[..., 0].float())
    if stretch is not None:                  # 말끝 늘이기 '~'
        d = d * stretch
    dur = torch.clamp(torch.round(d / speed), min=1).long().masked_fill(pad, 0)
    if MIN_FRAMES:                           # 음소별 최소 길이(짧아서 사라지는 ㄹ·된소리 폐쇄 보호), 프레임 = 11.6ms
        from soma_flow.text.korean import ID
        lo = torch.ones(len(M.kinds), dtype=torch.long, device=ids.device)
        for sym, n in MIN_FRAMES.items():
            if sym in ID:
                lo[ID[sym]] = int(n)
        dur = torch.maximum(dur, lo[ids]).masked_fill(pad, 0)
    if CODA_END_MIN:                         # 쉼 앞 받침 보호: '음,' 이 '으' 로, '셋!' 이 '세' 로 들리던 문제(받침이 1~2프레임으로 사라짐)
        from soma_flow.text.korean import ID, SYMS
        nxt = torch.cat([ids[:, 1:], ids[:, -1:]], 1)
        bound = torch.zeros(len(SYMS), dtype=torch.bool, device=ids.device)
        for s in (",", ".", "?", "!", "_", "<eos>", "<laugh>", "<breath>", "<hmm>", "<giggle>", "<sigh>"):
            if s in ID:
                bound[ID[s]] = True
        lo = torch.zeros(len(SYMS), dtype=torch.long, device=ids.device)
        for s in SYMS:
            if s.startswith("C") and len(s) == 2:
                lo[ID[s]] = CODA_END_MIN.get(s[1], CODA_END_MIN.get("*", 0))
        need = lo[ids] * bound[nxt].long()
        dur = torch.maximum(dur, need).masked_fill(pad, 0)
    h, _, _ = M.variance(h, pad, g, None, None, p_shift, p_scale, e_shift)
    global LAST_DUR
    LAST_DUR = (ids[0].detach().cpu().numpy(), dur[0].detach().cpu().numpy())   # 스튜디오 몸 움직임 그림용(음소별 길이)
    xe, fpad, inp = M.expand(h, dur)
    _, y2 = M.decode(xe, fpad, inp, g)
    return y2.float(), xe.float(), g.float(), fpad, frame_kinds(M, ids, dur, xe.shape[1]), inp.float()


# ── 무음·말끝 정리(학습 불필요) ───────────────────────────────
def clean_silence(w, sr=44100, thr_db=-42.0, hold_ms=40, ramp_ms=12):
    """말소리가 없는 구간(최대 대비 thr_db 아래)을 깨끗한 무음으로. 자음 꼬리를 자르지 않게 hold_ms 만큼 늘려 둔다.
       말이 끝난 뒤 남는 고역 잡음(지직)도 여기서 사라진다."""
    w = np.asarray(w, np.float32)
    n = int(sr * .01)
    if len(w) < n * 4:
        return w
    k = len(w) // n
    e = np.sqrt(np.mean(w[:k * n].reshape(k, n) ** 2, 1) + 1e-12)
    db = 20 * np.log10(e / (e.max() + 1e-12) + 1e-12)
    on = db > thr_db
    hold = max(1, hold_ms // 10)
    on = np.convolve(on.astype(float), np.ones(2 * hold + 1), "same") > 0
    g = np.repeat(on.astype(np.float32), n)
    g = np.concatenate([g, np.full(len(w) - len(g), g[-1] if len(g) else 1, np.float32)])
    r = max(1, int(sr * ramp_ms / 1000))
    g = np.convolve(g, np.ones(r) / r, "same").astype(np.float32)
    return w * g
