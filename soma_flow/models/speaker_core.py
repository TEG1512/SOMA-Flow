"""소마 말하는 법 v7 (Speaker7).

v6(Speaker3, 256차원·2헤드)과 다른 점
  1) 크기: 512차원 · 4헤드 · 인코더 6 · 디코더 6 (기본값, 바꿀 수 있음). 말하는 법 모델만 약 1.4억 파라미터.
  2) 확률적 운율(ProsodyFlow): 음소마다 [길이, 음높이, 세기] 를 '한 덩어리로' flow matching 으로 그린다.
     → 길이·억양·세기가 서로 맞물린 채(강조할 말은 길고 높고 세게) 말할 때마다 자연스럽게 달라진다.
     예전 DurFlow 는 길이만 따로, 음소 음높이·세기는 회귀(평균값)였다.
     회귀 예측기(VarPred)도 함께 남겨 둔다 → 'pros_mix' 로 평균(0)~완전 확률(1) 사이를 고를 수 있다.
  3) 의미 단위 보조 정답: HuBERT(chinese-hubert-base, GPT-SoVITS 와 같은 SSL) 9층 특징을 k-means 1024 로 묶은
     단위를 프레임마다 맞히게 한다(인코더를 펼친 표현 + 디코더 중간층 두 곳). 멜만 맞힐 때보다 발음 내용이
     더 단단하게 잡히고, 사람 말 수천 시간에서 배운 HuBERT 의 '소리-의미' 구조를 빌려 온다.
  4) 조절값(ctl)·문맥(ctx) 입구가 처음부터 모델 안에 있다(예전엔 학습 스크립트가 덧붙였다). 0 에서 시작.
합성 API 는 Speaker2/3 과 같다(cond · encode · variance · expand · decode · prior · dur · kinds) →
soma_flow.models.flow_mel.base_teacher2 / base_infer2 / infer.synth_with 를 그대로 쓴다."""
import math

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from soma_flow.models.legacy_tts import VarPred, sinus
from soma_flow.text.korean import KIND, SYMS
from soma_flow.models.flow import SIGMA, Block, t_embed
from soma_flow.models.acoustic import BODY, FFT, N_EMO, N_STYLE, NMEL, feat_table
from soma_flow.models.acoustic import _Speaker2_orig as _S2

D7, HEADS7, N_ENC7, N_DEC7 = 512, 4, 6, 6
N_UNITS = 1024
DUR_MU, DUR_SD = 1.6, 0.75            # log1p(프레임 수) 정규화 (soma_flow.models.flow_mel 와 같음)
CTL_N = 12                            # soma_flow.models.controls.NC
CTX_DIM = 384                         # soma_flow.models.context_embed.DIM (multilingual-e5-small)


class ProsodyFlow(nn.Module):
    """음소 단위 운율 [정규화 로그 길이, 음높이 z, 세기] 를 잡음에서 그려 낸다(flow matching, 직선 경로).
    조건 = 인코더 음소 표현 h, 조건 벡터 g(몸·감정·말투·조절값·문맥), 음소 종류."""

    CH = 3

    def __init__(self, dh=D7, d=384, layers=6, heads=4):
        super().__init__()
        self.d = d
        self.inp = nn.Linear(self.CH, d)
        self.hid = nn.Linear(dh, d)
        self.kind = nn.Embedding(5, d)
        self.temb = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.gemb = nn.Linear(dh, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, self.CH)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, xt, t, h, g, pad, kind):
        x = self.inp(xt) + self.hid(h) + self.kind(kind) + sinus(xt.shape[1], self.d, xt.device).to(xt.dtype)
        x = x.masked_fill(pad[..., None], 0)
        c = self.temb(t_embed(t, self.d).to(x.dtype)) + self.gemb(g)
        for b in self.blocks:
            x = b(x, c, pad)
        return self.out(self.norm(x)).masked_fill(pad[..., None], 0)

    @staticmethod
    def target(dur, pitch, energy, pad):
        """정답 (B,N,3). energy 가 None 이면(8kHz 위가 빈 녹음) 그 채널은 0, 손실에서 뺀다."""
        ld = (torch.log1p(dur.float()) - DUR_MU) / DUR_SD
        e = energy.float() if energy is not None else torch.zeros_like(ld)
        return torch.stack([ld, pitch.float(), e], -1).masked_fill(pad[..., None], 0)

    def loss(self, x1, h, g, pad, kind, has_energy=True):
        B = x1.shape[0]
        t = torch.rand(B, device=x1.device); tt = t[:, None, None]
        x0 = torch.randn_like(x1)
        xt = (1 - (1 - SIGMA) * tt) * x0 + tt * x1
        u = x1 - (1 - SIGMA) * x0
        v = self(xt, t, h, g, pad, kind)
        m = (~pad)[..., None].float()
        cm = torch.ones(1, 1, self.CH, device=x1.device)
        if not has_energy:
            cm[..., 2] = 0
        mm = m * cm
        return (((v.float() - u.float()) ** 2) * mm).sum() / mm.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, h, g, pad, kind, steps=10, temp=0.8):
        x = torch.randn(h.shape[0], h.shape[1], self.CH, device=h.device, dtype=h.dtype) * temp
        ts = torch.linspace(0, 1, steps + 1, device=h.device)
        for i in range(steps):
            x = x + (ts[i + 1] - ts[i]) * self(x, ts[i].expand(h.shape[0]), h, g, pad, kind)
        return x.masked_fill(pad[..., None], 0)


class Speaker7(nn.Module):
    def __init__(self, d=D7, heads=HEADS7, n_enc=N_ENC7, n_dec=N_DEC7, n_units=N_UNITS, pros_d=384, pros_layers=6,
                 n_states=None):
        super().__init__()
        from soma_flow.text.ipa import FEAT_DIM
        from soma_flow.models.voice_states import C as NS
        n_states = NS if n_states is None else n_states
        self.d, self.cfg = d, dict(d=d, heads=heads, n_enc=n_enc, n_dec=n_dec, n_units=n_units, pros_d=pros_d,
                                   pros_layers=pros_layers, n_states=n_states)
        # 목소리 상태(웃으며·울먹이며·속삭이며·숨차게·한숨·훌쩍·떨며·소리치며, 음소마다 0~1) → 음소 표현에 더함. 0 에서 시작.
        self.state = nn.Sequential(nn.Linear(n_states, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.state[2].weight); nn.init.zeros_(self.state[2].bias)
        self._state_ph = None
        self.emb = nn.Embedding(len(SYMS), d, padding_idx=0)
        self.kind = nn.Embedding(5, d)
        self.pos = nn.Linear(2, d)
        self.end = nn.Embedding(3, d)
        self.feat = nn.Linear(FEAT_DIM, d)
        self.unk = nn.Parameter(torch.zeros(d))
        self.body = nn.Sequential(nn.Linear(BODY, d), nn.SiLU(), nn.Linear(d, d))
        self.emo = nn.Embedding(N_EMO, d)
        self.inten = nn.Linear(1, d)
        self.style = nn.Embedding(N_STYLE, d)
        self.ctl = nn.Sequential(nn.Linear(2 * CTL_N, d), nn.SiLU(), nn.Linear(d, d))
        self.ctxp = nn.Sequential(nn.Linear(2 * CTX_DIM + 1, d), nn.SiLU(), nn.Linear(d, d))
        # 음질(UTMOS) 입구: [점수-3, 있음] → 말투와 음질을 따로 배운다. 합성 땐 q_ref(데이터 상위 5% 점수)로 고정.
        self.qual = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        for m in (self.ctl[2], self.ctxp[2], self.qual[2]):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.register_buffer("q_ref", torch.tensor(4.0))
        self.enc = nn.ModuleList([FFT(d, heads) for _ in range(n_enc)])
        self.dec = nn.ModuleList([FFT(d, heads) for _ in range(n_dec)])
        self.prior = nn.Linear(d, NMEL)
        self.dur, self.pitch, self.energy = VarPred(d=d), VarPred(d=d), VarPred(d=d)
        self.pitch_e = nn.Conv1d(1, d, 9, padding=4)
        self.energy_e = nn.Conv1d(1, d, 9, padding=4)
        self.inpos = nn.Linear(2, d)
        self.cond_dec = nn.Linear(d, d)
        self.enc_n, self.dec_n = nn.LayerNorm(d), nn.LayerNorm(d)
        self.out = nn.Linear(d, NMEL)
        self.post = nn.Sequential(*[m for i in range(5) for m in
                                    (nn.Conv1d(NMEL if i == 0 else 512, 512 if i < 4 else NMEL, 5, padding=2),
                                     nn.Tanh() if i < 4 else nn.Identity())])
        self.unit_enc = nn.Linear(d, n_units)          # 인코더를 펼친 표현 → HuBERT 단위
        self.unit_dec = nn.Linear(d, n_units)          # 디코더 중간층 → HuBERT 단위
        self.pros = ProsodyFlow(d, pros_d, pros_layers)
        self.register_buffer("kinds", torch.tensor(KIND))
        self.register_buffer("feat_tab", torch.from_numpy(feat_table()), persistent=False)
        self._extra = self._ctl = self._ctx = self._pros_pe = None
        self._qual = None                              # 학습: (B,2) 클립 음질 · None 이면 q_ref(최고 음질)로 합성
        self.pros_mix = 1.0                            # 0 = 회귀 평균, 1 = flow 표본 그대로
        self._mid = None

    # ── 조건 ────────────────────────────────────────────────────────────────
    def cond(self, body, emo, inten, style):
        e = self.emo(emo) * (1 + self.inten(inten[:, None].float() / 3))
        g = self.body(body) + e + self.style(style)
        # 값이 없으면(None) 학습 때 drop 과 같은 0벡터(mask 0)를 통과시킨다 → 학습·합성 조건 일치(편향값까지 같게)
        ctl = self._ctl if self._ctl is not None else torch.zeros(1, 2 * CTL_N, device=g.device)
        ctx = self._ctx if self._ctx is not None else torch.zeros(1, 2 * CTX_DIM + 1, device=g.device)
        g = g + self.ctl(ctl.to(g.dtype)).expand(g.shape[0], -1)
        g = g + self.ctxp(ctx.to(g.dtype)).expand(g.shape[0], -1)
        q = self._qual
        if q is None:
            q = torch.stack([self.q_ref - 3, torch.ones_like(self.q_ref)])[None]
        g = g + self.qual(q.to(g.dtype)).expand(g.shape[0], -1)
        return g

    def encode(self, ids, pos, g):
        pad = ids == 0
        if self._extra is None:
            feat, kind = self.feat_tab[ids], self.kinds[ids]
            known = torch.ones_like(ids, dtype=self.unk.dtype)
        else:
            feat, kind, known = self._extra
            known = known.to(self.unk.dtype)
        e = self.emb(ids) * known[..., None] + self.unk * (1 - known)[..., None]
        x = e + self.kind(kind) + self.pos(pos[..., :2]) + self.end(pos[..., 2].long()) + self.feat(feat.to(e.dtype))
        x = x * 4.0 + sinus(ids.shape[1], self.d, ids.device) + g[:, None]
        x = x.masked_fill(pad[..., None], 0)
        for l in self.enc:
            x = l(x, pad)
        return self.enc_n(x).masked_fill(pad[..., None], 0), pad

    def with_state(self, h):
        """음소 표현에 목소리 상태를 더한다(self._state_ph: (B,N,C), 모양이 맞을 때만)"""
        sp = self._state_ph
        if sp is None or sp.shape[:2] != h.shape[:2]:
            return h
        return h + self.state(sp.to(h.dtype))

    def variance(self, h, pad, g, pitch=None, energy=None, p_shift=0., p_scale=1., e_shift=0.):
        h = self.with_state(h)
        hp = h + g[:, None]
        pp, ep = self.pitch(hp, pad)[..., 0], self.energy(hp, pad)[..., 0]
        pe, self._pros_pe = self._pros_pe, None
        if pitch is None and pe is not None and pe[0].shape == pp.shape:   # ProsodySampler 가 그려 둔 운율
            ps = pp + (pe[0].to(pp.dtype) - pp) * self.pros_mix
            es = ep + (pe[1].to(ep.dtype) - ep) * self.pros_mix
        else:
            ps, es = pp, ep
        pv = pitch if pitch is not None else (ps * p_scale + p_shift)
        ev = energy if energy is not None else (es + e_shift)
        h = h + self.pitch_e(pv[:, None].to(h.dtype)).transpose(1, 2) + self.energy_e(ev[:, None].to(h.dtype)).transpose(1, 2)
        return h.masked_fill(pad[..., None], 0), pp, ep

    expand = staticmethod(_S2.expand)

    def decode(self, x, pad, inp, g):
        x = x + self.inpos(inp.to(x.dtype)) + self.cond_dec(g)[:, None] + sinus(x.shape[1], self.d, x.device)
        x = x.masked_fill(pad[..., None], 0)
        mid = len(self.dec) // 2
        for i, l in enumerate(self.dec):
            x = l(x, pad)
            if i == mid - 1:
                self._mid = x                          # 학습 때 의미 단위 손실이 쓴다
        y = self.out(self.dec_n(x))
        y2 = y + self.post(y.transpose(1, 2)).transpose(1, 2)
        return y.masked_fill(pad[..., None], 0), y2.masked_fill(pad[..., None], 0)

    @torch.no_grad()
    def infer(self, ids, pos, body, emo, inten, style, speed=1.0, p_shift=0., p_scale=1., e_shift=0., temp=0.8):
        """flow 디코더 없이 바로 멜(점검용). 운율은 ProsodyFlow 로 그린다."""
        g = self.cond(body, emo, inten, style)
        h, pad = self.encode(ids, pos, g)
        d = ProsodySampler(self).sample(h, g, pad, self.kinds[ids], temp=temp)
        dur = torch.clamp(torch.round(d / speed), min=1).long().masked_fill(pad, 0)
        h, _, _ = self.variance(h, pad, g, None, None, p_shift, p_scale, e_shift)
        x, fpad, inp = self.expand(h, dur)
        _, y = self.decode(x, fpad, inp, g)
        return y, dur


class ProsodySampler:
    """soma_flow.models.flow_mel.base_infer2 의 dur_flow 자리에 넣는 물건. 길이를 돌려주고, 같이 그린 음높이·세기는
    M._pros_pe 에 맡겨 둔다 → 바로 뒤의 M.variance 가 그것을 쓴다."""

    def __init__(self, M, steps=10, mix=None):
        self.M, self.steps = M, steps
        if mix is not None:
            M.pros_mix = mix

    @torch.no_grad()
    def sample(self, h, g, pad, kind, steps=None, temp=0.8):
        M = self.M
        h = M.with_state(h)                                                    # 웃으며·울먹이며 … 길이·억양도 바뀐다
        x = M.pros.sample(h, g, pad, kind, steps or self.steps, temp).float()
        reg = M.dur(h + g[:, None], pad)[..., 0].float().clamp(min=0)          # 회귀 예측 log1p(길이)
        ld = (x[..., 0] * DUR_SD + DUR_MU)
        ld = reg + (ld - reg) * M.pros_mix
        M._pros_pe = (x[..., 1], x[..., 2])
        return torch.expm1(ld).clamp(min=0).masked_fill(pad, 0)


def n_params(m):
    return round(sum(p.numel() for p in m.parameters()) / 1e6, 1)


def load_speaker7(path, dev):
    s = torch.load(path, map_location=dev, weights_only=False)
    cfg = s.get("cfg", {})
    if cfg.get("v8"):                                   # SOMA Flow V8 (음표 입구·몸 CFG)
        from soma_flow.models.speaker import Speaker8
        M = Speaker8(**cfg).to(dev).eval()
    else:
        M = Speaker7(**cfg).to(dev).eval()
    M.load_state_dict(s["M"])
    return M, s


def make_flowpair(dh=D7):
    """soma_flow.models.flow_mel.FlowPair 와 같은 구조, 말하는 법 모델 표현 차원만 dh(=512). (CondFlow 가 만들 때 DH·DG 를 읽는다)"""
    from soma_flow.models import flow_mel as F2
    old = F2.DH, F2.DG
    F2.DH, F2.DG = dh, dh
    try:
        return F2.FlowPair()
    finally:
        F2.DH, F2.DG = old


def load_matching(module, sd):
    """모양이 같은 가중치만 넣는다(예전 세대 flow → v7 flow: h·g 입구만 크기가 다르다). 넣지 못한 이름을 돌려준다."""
    cur = module.state_dict()
    ok = {k: v for k, v in sd.items() if k in cur and cur[k].shape == v.shape}
    module.load_state_dict(ok, strict=False)
    return sorted(set(cur) - set(ok))


def frame_to_phone(path, frames):
    """MAS 정렬(B,N,T)으로 프레임 값(B,T,C) → 음소 평균(B,N,C)"""
    d = path.sum(2, keepdim=True).clamp(min=1)
    return torch.einsum("bnt,btc->bnc", path, frames.to(path.dtype)) / d


def teacher7(M, ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style, K=None, states=None, notes=None):
    """soma_flow.models.flow_mel.base_teacher2 와 같되, 프레임 목소리 상태(B,T,C)를 정렬로 음소에 옮겨 넣는다."""
    from soma_flow.models.flow_mel import _fit, frame_kinds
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
    # A2 (S1 train8 과 같게): 음높이 정답은 유성 프레임만 평균, 유성 프레임 없는 음소는 예전 식
    pvw = torch.einsum("bnt,bt->bn", path, vu.float())
    pt = torch.where(pvw > 0, torch.einsum("bnt,bt->bn", path, pz * vu.float()) / pvw.clamp(min=1e-6),
                     torch.einsum("bnt,bt->bn", path, pz) / d)
    et = torch.einsum("bnt,bt->bn", path, xf.mean(-1)) / d if K == _N else None
    if states is not None:
        T = min(states.shape[1], path.shape[2])
        M._state_ph = frame_to_phone(path[..., :T], states[:, :T])
    if getattr(M, "_artic_frames", None) is not None:  # V8 발성 기관
        Ta = min(M._artic_frames.shape[1], path.shape[2])
        M._artic_ph = frame_to_phone(path[..., :Ta], M._artic_frames[:, :Ta].float())
    if notes is not None and hasattr(M, "note"):        # V8 SVS: 프레임 음표 → 음소 음표
        from soma_flow.models.speaker import note_vec
        Tn = min(notes.shape[1], path.shape[2]); nf_ = notes[:, :Tn].float()
        cnt = torch.einsum("bnt,bt->bn", path[..., :Tn], (nf_ > 0).float())
        M._note_ph = note_vec(torch.einsum("bnt,bt->bn", path[..., :Tn], nf_) / cnt.clamp(min=1e-6), (cnt > 0).float())
    add_weak_laugh(M, ids)
    try:
        hv, _, _ = M.variance(hh, pad, g, pt, et)
    finally:
        M._state_ph = None
        if hasattr(M, "_note_ph"):
            M._note_ph = None
        if hasattr(M, "_artic_ph"):
            M._artic_ph = None
    xe, pad2, inp = M.expand(hv, dur)
    _, y2 = M.decode(xe, pad2, inp, g)
    T = x.shape[1]
    return _fit(y2.float(), T), _fit(xe.float(), T), g.float(), frame_kinds(M, ids, dur, T), _fit(inp.float(), T)


def states_batch(UN, rows, T, dev, drop=0.0):
    """학습 배치의 프레임 목소리 상태 (B,T,C). 측정값이 없는 클립은 0. drop: 클립째 0 으로(상태 없이도 말하게)"""
    from soma_flow.models.voice_states import C as NS
    out = torch.zeros(len(rows), T, NS)
    if UN is None or getattr(UN, "S", None) is None:
        return out.to(dev)
    import random as _r
    for i, r in enumerate(rows):
        s = UN.get_states(r["path"])
        if s is None or _r.random() < drop:
            continue
        n = min(len(s), T)
        out[i, :n] = torch.from_numpy(s[:n])
    return out.to(dev)


_WEAK = {}


def weak_laugh(ids):
    """받아쓰기 기반 '웃으며' 표시(B,N): 웃음 기호(<laugh>·<giggle>) 자체 1.0, 바로 앞·뒤 어절 0.5.
    웃음 전용 판별기(laughter-detection)는 우리 데이터에서 웃음 표시 있는/없는 클립을 거의 못 가려(0.5 넘는 비율 33% 대 27%)
    쓰지 않았다(저자 지정 1번: 판별기가 잘 맞을 때만 함께 쓴다)."""
    from soma_flow.text.korean import ID
    key = ids.device
    if key not in _WEAK:
        lau = [ID[s] for s in ("<laugh>", "<giggle>") if s in ID]
        bnd = [ID[s] for s in ("_", ",", ".", "?", "!", "<bos>", "<eos>") if s in ID]
        _WEAK[key] = (torch.tensor(lau, device=key), torch.tensor(bnd, device=key))
    lau, bnd = _WEAK[key]
    is_l = torch.isin(ids, lau)
    out = torch.zeros(ids.shape, dtype=torch.float32, device=ids.device)
    if not is_l.any():
        return out
    is_b = torch.isin(ids, bnd) | is_l
    ic, bc = is_l.cpu().numpy(), is_b.cpu().numpy()
    o = out.cpu().numpy()
    for b_, n in zip(*np.nonzero(ic)):
        o[b_, n] = 1.0
        for step in (-1, 1):                         # 앞 어절 · 뒤 어절
            k = n + step
            while 0 <= k < ids.shape[1] and bc[b_, k] and not ic[b_, k]:
                k += step                            # 바로 붙은 쉼·띄어쓰기 건너뛰기
            while 0 <= k < ids.shape[1] and not bc[b_, k]:
                o[b_, k] = max(o[b_, k], 0.5); k += step
    return torch.from_numpy(o).to(ids.device)


def add_weak_laugh(M, ids):
    """M._state_ph 의 '웃으며' 채널에 받아쓰기 기반 표시를 더한다(큰 값 우선). 상태가 없으면 0 상태를 만든다."""
    w = weak_laugh(ids)
    if not w.any():
        return
    from soma_flow.models.voice_states import C as NS
    if M._state_ph is None or M._state_ph.shape[:2] != ids.shape:
        M._state_ph = torch.zeros(*ids.shape, NS, device=ids.device)
    sp = M._state_ph.clone()
    sp[..., 0] = torch.maximum(sp[..., 0], w.to(sp.dtype))
    M._state_ph = sp


def qual_batch(UN, rows, dev, drop=0.15):
    """클립 음질 (B,2): [UTMOS-3, 1]. 모르는 클립·drop 은 [0, 0](모름). UN = ssl_units.Units"""
    import random as _r
    q = torch.zeros(len(rows), 2)
    Q = getattr(UN, "Q", None) if UN is not None else None
    if Q:
        for i, r in enumerate(rows):
            v = Q.get(r["path"])
            if v is not None and _r.random() >= drop:
                q[i, 0] = float(v) - 3; q[i, 1] = 1
    return q.to(dev)
