"""SOMA Flow V8 말하는 법 모델 Speaker8 = Speaker7 + (SOMA_FLOW_V8_PLAN.md 2-1 · 2-2 · 2-4)
  · 음표 입구(SVS): 음소마다 [음표 높이(정규화), 음표 있음, 노래 배치] → 0 에서 시작하는 MLP 로 음소 표현에 더함.
    인코더 '뒤'(variance 단계)에 넣어 MAS 정렬은 글자만 보고, 길이·음높이·세기·멜은 음표를 본다.
  · 말하기 몸 CFG(B1): 학습 때 15% 배치는 몸 벡터를 학습된 '빈 몸'으로 → 합성 때 g = g빈몸 + w·(g − g빈몸), w = body_cfg.
    조건 벡터 단계라 한 번만 계산(flow 를 두 번 돌리지 않음).
  · A1: 회귀 음높이·세기 예측기는 h.detach() (평균값 손실이 인코더로 흐르지 않게)
  · A3: 인코더가 쓴 음소 종류(kind)를 self._kind_cur 에 두고 운율 flow·sampler 가 같은 것을 씀
불러오기: load_speaker7 이 체크포인트의 v8=True 를 보고 이 클래스를 만든다."""
import torch
import torch.nn as nn

from soma_flow.models.speaker_core import ProsodySampler, Speaker7

NOTE_IN = 3
NOTE_MU, NOTE_SD = 64.0, 8.0          # MIDI 정규화


class Speaker8(Speaker7):
    def __init__(self, *a, body_cfg_p=0.15, **k):
        k.pop("v8", None)
        super().__init__(*a, **k)
        d = self.d
        self.cfg.update(v8=True)
        self.note = nn.Sequential(nn.Linear(NOTE_IN, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.note[2].weight); nn.init.zeros_(self.note[2].bias)
        self.body_null = nn.Parameter(torch.zeros(self.body[0].in_features))
        self.body_cfg_p = body_cfg_p
        self.body_cfg = 1.0                 # 합성 때 몸 CFG 배율(1 = 끔)
        self._note_ph = None                # (B,N,3)
        # 발성 기관 입구(soma_flow.articulatory.features): 음소마다 [조음 궤적 10 + 기관 상수 5 + 있음 표시 2] → 0 에서 시작
        from soma_flow.articulatory.features import DIM as _AD
        self.artic = nn.Sequential(nn.Linear(_AD, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.artic[2].weight); nn.init.zeros_(self.artic[2].bias)
        self.art_dec = nn.Linear(d, 9)       # 디코더 중간층 → 프레임 기관 값(되맞히기: 입구를 '따르게' 만드는 손실)
        self._artic_ph = None               # (B,N,DIM)
        self._artic_frames = None           # 학습: (B,T,DIM) → 정렬로 음소에
        self._kind_cur = None
        self._body_drop = None              # 학습: (B,) bool — 빈 몸으로 바꿀 배치

    # ── 조건: 빈 몸 · 몸 CFG ─────────────────────────────────────────────
    def cond(self, body, emo, inten, style):
        if self._body_drop is not None:
            body = torch.where(self._body_drop[:, None], self.body_null.to(body.dtype).expand_as(body), body)
        g = super().cond(body, emo, inten, style)
        if not self.training and self.body_cfg != 1.0:
            g0 = super().cond(self.body_null.to(body.dtype).expand_as(body), emo, inten, style)
            g = g0 + self.body_cfg * (g - g0)
        return g

    def encode(self, ids, pos, g):
        self._kind_cur = self._extra[1] if self._extra is not None else self.kinds[ids]
        return super().encode(ids, pos, g)

    def with_note(self, h):
        a = self._artic_ph
        if a is None and getattr(self, "_artic_const", None) is not None:      # 합성: 발성 기관 상수만
            from soma_flow.articulatory.features import const_only
            a = const_only(self._artic_const, h.shape[1], h.device).expand(h.shape[0], -1, -1)
        if a is not None and a.shape[:2] == h.shape[:2]:
            h = h + self.artic(a.to(h.dtype))
        n = self._note_ph
        if n is None or n.shape[:2] != h.shape[:2]:
            return h
        return h + self.note(n.to(h.dtype))

    def variance(self, h, pad, g, pitch=None, energy=None, p_shift=0., p_scale=1., e_shift=0.):
        h = self.with_note(self.with_state(h))
        hp = (h + g[:, None]).detach() if self.training else h + g[:, None]          # A1
        pp, ep = self.pitch(hp, pad)[..., 0], self.energy(hp, pad)[..., 0]
        pe, self._pros_pe = self._pros_pe, None
        if pitch is None and pe is not None and pe[0].shape == pp.shape:
            ps = pp + (pe[0].to(pp.dtype) - pp) * self.pros_mix
            es = ep + (pe[1].to(ep.dtype) - ep) * self.pros_mix
        else:
            ps, es = pp, ep
        pv = pitch if pitch is not None else (ps * p_scale + p_shift)
        ev = energy if energy is not None else (es + e_shift)
        h = h + self.pitch_e(pv[:, None].to(h.dtype)).transpose(1, 2) + self.energy_e(ev[:, None].to(h.dtype)).transpose(1, 2)
        return h.masked_fill(pad[..., None], 0), pp, ep

    def kind_for(self, ids):
        k = self._kind_cur
        return k if k is not None and k.shape == ids.shape else self.kinds[ids]


class ProsodySampler8(ProsodySampler):
    """A3: 인코더와 같은 음소 종류 · 음표 입구 반영 · (선택) 고정 길이(악보) 사용"""

    def __init__(self, M, steps=10, mix=None, fixed_dur=None):
        super().__init__(M, steps, mix)
        self.fixed = fixed_dur

    @torch.no_grad()
    def sample(self, h, g, pad, kind, steps=None, temp=0.8):
        M = self.M
        if getattr(M, "_kind_cur", None) is not None and M._kind_cur.shape == kind.shape:
            kind = M._kind_cur
        h = M.with_note(h) if hasattr(M, "with_note") else h
        d = super().sample(h, g, pad, kind, steps, temp)
        self.fixed_used = self.fixed is not None and self.fixed.shape == d.shape
        if self.fixed_used:
            return self.fixed.to(d.dtype).masked_fill(pad, 0)
        return d


def note_vec(midi, has, sing=1.0):
    """(B,N) MIDI·있음 → (B,N,3)"""
    return torch.stack([(midi.float() - NOTE_MU) / NOTE_SD * has, has.float(), torch.full_like(has.float(), sing) * has], -1)
