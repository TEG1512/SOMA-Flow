"""소마 말하는 법 v2: 발음 기호 → 128밴드 멜(BigVGAN 입력).

FastSpeech2 + MAS(스스로 정렬) 구조. v1 과 다른 점
  - 출력이 BigVGAN 멜(128) → 검증된 보코더로 사람 녹음 수준 음질.
  - 조건 = 몸 벡터(258: 유성 멜 평균·표준편차 + 로그 음높이 평균·표준편차) + 감정(4) × 강도 + 말투 스타일(5).
    화자 번호는 쓰지 않는다 → 소마 몸 벡터로 학습 화자 누구도 아닌 음색을 낸다.
  - 음높이는 '화자 기준 z-점수'로 예측한다 → 억양 모양은 사람들에게서, 음높이 높이는 몸에서.
  - 디코더 출력 + 포스트넷 + 음높이 프레임 보정(무성/유성, 프레임 단위 억양 미세 곡선)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from soma_flow.models.legacy_tts import VarPred, mas, sinus  # noqa: F401  (MAS 는 학습 스크립트가 씀)


class FFT(nn.Module):
    """pre-LN 블록. v1/v2 초기의 post-LN 블록은 학습률이 높을 때 디코더가 평균값만 내도록 무너졌다."""

    def __init__(self, d=256, heads=2, k=9, p=.1):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.c1, self.c2 = nn.Conv1d(d, d * 4, k, padding=k // 2), nn.Conv1d(d * 4, d, 1)
        self.drop = nn.Dropout(p)

    def forward(self, x, pad):
        y = self.n1(x)
        a, _ = self.att(y, y, y, key_padding_mask=pad, need_weights=False)
        x = (x + self.drop(a)).masked_fill(pad[..., None], 0)
        y = self.n2(x).masked_fill(pad[..., None], 0)
        y = self.c2(F.gelu(self.c1(y.transpose(1, 2)))).transpose(1, 2)
        return (x + self.drop(y)).masked_fill(pad[..., None], 0)
from soma_flow.text.korean import KIND, SYMS

D = 256
NMEL = 128
BODY = NMEL * 2 + 2
N_EMO, N_STYLE = 8, 5          # 감정: 0 중립 1 기쁨 2 슬픔 3 화남 | v5 부터 4 놀람 5 두려움 6 사랑스러움(애교) 7 여유
EMO7 = {"neutral": 0, "happy": 1, "sad": 2, "angry": 3, "surprised": 4, "fear": 5, "love": 6}   # v5 이상 모델(emo7=True)에서만
EMO = {"neutral": 0, "none": 0, "happy": 1, "joy": 1, "excited": 1, "playful": 1, "cute": 1, "sad": 2, "angry": 3, "annoyed": 3}
STYLE = {"read": 0, "anime": 1, "talk": 2, "kind": 3, "other": 4}


class Speaker2(nn.Module):
    def __init__(self, n_enc=6, n_dec=6):
        super().__init__()
        self.emb = nn.Embedding(len(SYMS), D, padding_idx=0)
        self.kind = nn.Embedding(5, D)
        self.pos = nn.Linear(2, D)
        self.end = nn.Embedding(3, D)
        self.body = nn.Sequential(nn.Linear(BODY, D), nn.SiLU(), nn.Linear(D, D))
        self.emo = nn.Embedding(N_EMO, D)
        self.inten = nn.Linear(1, D)
        self.style = nn.Embedding(N_STYLE, D)
        self.enc = nn.ModuleList([FFT() for _ in range(n_enc)])
        self.dec = nn.ModuleList([FFT() for _ in range(n_dec)])
        self.prior = nn.Linear(D, NMEL)
        self.dur, self.pitch, self.energy = VarPred(), VarPred(), VarPred()
        self.pitch_e = nn.Conv1d(1, D, 9, padding=4)
        self.energy_e = nn.Conv1d(1, D, 9, padding=4)
        self.inpos = nn.Linear(2, D)
        self.cond_dec = nn.Linear(D, D)
        self.enc_n, self.dec_n = nn.LayerNorm(D), nn.LayerNorm(D)
        self.out = nn.Linear(D, NMEL)
        self.post = nn.Sequential(*[m for i in range(5) for m in
                                    (nn.Conv1d(NMEL if i == 0 else 512, 512 if i < 4 else NMEL, 5, padding=2),
                                     nn.Tanh() if i < 4 else nn.Identity())])
        self.register_buffer("kinds", torch.tensor(KIND))

    def load_state_dict(self, sd, strict=True, assign=False):
        """예전 체크포인트(웃음 기호·감정 종류가 더 적던 때)도 불러온다. 새 자리는 지금 초기값 그대로 둔다."""
        sd = dict(sd)
        for k in ("emb.weight", "emo.weight"):
            w, cur = sd.get(k), dict(self.named_parameters())[k]
            if w is not None and w.shape[0] < cur.shape[0]:
                sd[k] = torch.cat([w.to(cur.dtype), cur.data[w.shape[0]:].to(w.device) * .1], 0)
        if "kinds" in sd and sd["kinds"].shape != self.kinds.shape:
            sd["kinds"] = self.kinds.to(sd["kinds"].device)
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def cond(self, body, emo, inten, style):
        e = self.emo(emo) * (1 + self.inten(inten[:, None].float() / 3))
        return self.body(body) + e + self.style(style)

    def encode(self, ids, pos, g):
        pad = ids == 0
        x = self.emb(ids) + self.kind(self.kinds[ids]) + self.pos(pos[..., :2]) + self.end(pos[..., 2].long())
        x = x * math.sqrt(D) / 4 + sinus(ids.shape[1], D, ids.device) + g[:, None]
        x = x.masked_fill(pad[..., None], 0)
        for l in self.enc:
            x = l(x, pad)
        return self.enc_n(x).masked_fill(pad[..., None], 0), pad

    def variance(self, h, pad, g, pitch=None, energy=None, p_shift=0., p_scale=1., e_shift=0.):
        hp = h + g[:, None]
        pp, ep = self.pitch(hp, pad)[..., 0], self.energy(hp, pad)[..., 0]
        pv = pitch if pitch is not None else (pp * p_scale + p_shift)
        ev = energy if energy is not None else (ep + e_shift)
        h = h + self.pitch_e(pv[:, None].to(h.dtype)).transpose(1, 2) + self.energy_e(ev[:, None].to(h.dtype)).transpose(1, 2)
        return h.masked_fill(pad[..., None], 0), pp, ep

    @staticmethod
    def expand(h, dur):
        B = h.shape[0]
        T = max(1, int(dur.sum(1).max().item()))
        out = h.new_zeros(B, T, h.shape[2]); inp = h.new_zeros(B, T, 2)
        pad = torch.ones(B, T, dtype=torch.bool, device=h.device)
        for b in range(B):
            idx = torch.repeat_interleave(torch.arange(h.shape[1], device=h.device), dur[b])
            L = len(idx)
            if not L:
                continue
            out[b, :L] = h[b, idx]; pad[b, :L] = False
            d = dur[b][idx].float()
            start = torch.cumsum(dur[b], 0)[idx] - dur[b][idx]
            fr = (torch.arange(L, device=h.device) - start).float()
            inp[b, :L, 0] = fr / d.clamp(min=1); inp[b, :L, 1] = torch.log1p(d) / 4
        return out, pad, inp

    def decode(self, x, pad, inp, g):
        x = x + self.inpos(inp.to(x.dtype)) + self.cond_dec(g)[:, None] + sinus(x.shape[1], D, x.device)
        x = x.masked_fill(pad[..., None], 0)
        for l in self.dec:
            x = l(x, pad)
        y = self.out(self.dec_n(x))
        y2 = y + self.post(y.transpose(1, 2)).transpose(1, 2)
        return y.masked_fill(pad[..., None], 0), y2.masked_fill(pad[..., None], 0)

    @torch.no_grad()
    def infer(self, ids, pos, body, emo, inten, style, speed=1.0, p_shift=0., p_scale=1., e_shift=0.):
        g = self.cond(body, emo, inten, style)
        h, pad = self.encode(ids, pos, g)
        ld = self.dur(h + g[:, None], pad)[..., 0]
        dur = torch.clamp(torch.round(torch.expm1(ld.float()) / speed), min=1).long().masked_fill(pad, 0)
        h, _, _ = self.variance(h, pad, g, None, None, p_shift, p_scale, e_shift)
        x, fpad, inp = self.expand(h, dur)
        _, y = self.decode(x, fpad, inp, g)
        return y, dur


# ── v6: 다국어 소리 특징 입력 ─────────────────────────────────────────────
class Speaker3(Speaker2):
    """Speaker2 + IPA 조음 특징(48차원) 입력. 특징층은 0 으로 시작 → 예전 체크포인트를 넣으면 출력이 그대로.
    기호표에 없는 소리(베트남어·태국어·중국어 등)는 known=0 으로 넣고, 기호 임베딩 대신 공용 unk + 특징으로 나타낸다.
    M._extra = (feat (B,N,48), kind (B,N), known (B,N)) 가 있으면 그것을, 없으면 기호 번호에서 특징을 찾아 쓴다."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        from soma_flow.text.ipa import FEAT_DIM
        self.feat = nn.Linear(FEAT_DIM, D)
        nn.init.zeros_(self.feat.weight); nn.init.zeros_(self.feat.bias)
        self.unk = nn.Parameter(torch.zeros(D))
        self.register_buffer("feat_tab", torch.from_numpy(feat_table()), persistent=False)
        self._extra = None

    def load_state_dict(self, sd, strict=True, assign=False):
        sd = dict(sd)
        cur = self.state_dict()
        for k in ("feat.weight", "feat.bias", "unk"):
            sd.setdefault(k, cur[k])
        return super().load_state_dict(sd, strict=strict, assign=assign)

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
        x = x * math.sqrt(D) / 4 + sinus(ids.shape[1], D, ids.device) + g[:, None]
        x = x.masked_fill(pad[..., None], 0)
        for l in self.enc:
            x = l(x, pad)
        return self.enc_n(x).masked_fill(pad[..., None], 0), pad


_FT = None


def feat_table():
    """기호 번호 → 48차원 특징 (한·일·영 기호를 IPA 로 옮겨 계산)."""
    global _FT
    if _FT is None:
        import numpy as np
        from soma_flow.text.ipa import FEAT_DIM, BOUND as IB, sym_to_ipa, seg_feat
        t = np.zeros((len(SYMS), FEAT_DIM), np.float32)
        for i, s in enumerate(SYMS):
            if s.startswith("<") and s != "<laugh>":
                continue
            ipa, st = sym_to_ipa(s)
            t[i] = seg_feat(ipa, 0, st)
        _FT = t
    return _FT


_Speaker2_orig = Speaker2
Speaker2 = Speaker3        # 모든 학습·합성 코드가 새 모델을 쓴다(예전 체크포인트도 같은 소리)
