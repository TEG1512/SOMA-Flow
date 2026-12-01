"""노래 커버(목소리 변환) 모델 SingVC: 원곡 보컬의 [발음 내용 · 음높이 곡선 · 셈여림] + 소마 몸 벡터 → 소마 목소리 멜.

RVC 와 다른 점
  - 음색은 목표 가수 녹음이 아니라 '몸 벡터'(258차원)로만 정한다 → 말하는 소마와 노래하는 소마가 같은 몸.
  - 멜은 flow matching 으로 그린다(잡음 → 멜, 16단계). 말하기 쪽 멜 flow(12블록·512차원)의 가중치에서 시작한다.
  - 소리는 노래로 추가 학습한 BigVGAN 이 낸다.
입력(프레임 = 512샘플 @44.1kHz)
  cont  (T,256)  발음 내용(Whisper 인코더 PCA, 50Hz → 멜 프레임으로 보간)
  f0c   (T,2)    [정규화 로그 f0(무성은 보간), 유성 ±1]
  loud  (T,1)    프레임 크기(dB, 문장 최대 기준) / 20
  body  (B,258)  몸 벡터(정규화)"""
import math
import os
from soma_flow.paths import SING_CKPT_DIR

import torch
import torch.nn as nn
import torch.nn.functional as F

from soma_flow.models.legacy_tts import sinus
from soma_flow.models.flow import SIGMA, Block, t_embed

NMEL, CDIM, BODY = 128, 256, 258
ART_IN = 6                                         # 기관 상수 5(성도 길이·H1−H2·기울기·숨 섞임·비강, z) + 있음 표시 1


class SingVC(nn.Module):
    def __init__(self, d=512, layers=12, heads=8, gdim=256, body_mod=False, body_cfg=False, artic=False):
        """gdim: 몸 표현 차원(v7 공유 gemb 는 512). body_mod: 블록마다 몸 전용 AdaLN 변조. body_cfg: '빈 몸' 학습(CFG).
        기본값은 예전 체크포인트(v6c 등)와 똑같은 구조."""
        super().__init__()
        self.d = d
        self.cfg = dict(d=d, layers=layers, heads=heads, gdim=gdim, body_mod=body_mod, body_cfg=body_cfg, artic=artic)
        # 발성 기관 입구(V8): 기관 상수 5개(z) + 있음 표시 1 → 몸 표현에 더함. 마지막 층 0 시작 → 처음엔 v6b 와 출력이 똑같다.
        self.art = nn.Sequential(nn.Linear(ART_IN, 64), nn.SiLU(), nn.Linear(64, gdim)) if artic else None
        if self.art is not None:
            nn.init.zeros_(self.art[2].weight); nn.init.zeros_(self.art[2].bias)
        self._art = None                                   # (B,6) 이번 배치·구절의 기관 상수 — 호출하는 쪽이 넣고 비운다
        self.cproj = nn.Sequential(nn.Linear(CDIM, 384), nn.SiLU(), nn.Linear(384, NMEL))    # 발음 내용 → '흐린 멜' 자리
        self.inp = nn.Linear(NMEL * 2, d)                                                     # [x_t, 흐린 멜] (말하기 멜 flow 와 같은 모양)
        self.f0p = nn.Sequential(nn.Conv1d(2, d, 5, padding=2), nn.SiLU(), nn.Conv1d(d, d, 5, padding=2))
        self.loud = nn.Conv1d(1, d, 5, padding=2)
        self.cmix = nn.Conv1d(CDIM, d, 3, padding=1)
        self.body = nn.Sequential(nn.Linear(BODY, gdim), nn.SiLU(), nn.Linear(gdim, gdim))
        self.temb = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.gemb = nn.Linear(gdim, d)
        # 몸 전용 블록 변조: 몸이 시간 임베딩과 섞인 c 하나로만 들어가 약하게 듣던 문제 → 블록마다 몸만 보는 경로(0 시작)
        self.bmod = nn.ModuleList([nn.Linear(gdim, d * 6) for _ in range(layers)]) if body_mod else None
        if self.bmod is not None:
            for m in self.bmod:
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # CFG: 학습 때 일부 배치의 몸을 '빈 몸'으로 → 생성 때 v = v빈 + w(v소마 - v빈) 로 몸 차이를 키움
        self.null = nn.Parameter(torch.zeros(BODY)) if body_cfg else None
        self.cfg_drop = 0.0
        # 발음 특징에서 가수 정보 빼기(약한 기울기 반전): 흐린 멜(cproj)로 몸 벡터를 맞히는 머리
        self.grl = nn.Linear(NMEL, BODY) if body_cfg else None
        self._mu = None
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, NMEL)
        for m in (self.out, self.loud, self.cmix):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def warm_start(self, mel_flow_sd, speaker_sd=None):
        """말하기 쪽 멜 flow(FlowPair.mel)와 말하는 법 모델의 몸 MLP 가중치를 모양이 맞는 것만 이어받는다."""
        own = self.state_dict()
        take = {k: v for k, v in mel_flow_sd.items() if k in own and own[k].shape == v.shape and not k.startswith("out.")}
        if speaker_sd:
            take.update({k: v for k, v in speaker_sd.items() if k.startswith("body.") and k in own and own[k].shape == v.shape})
        self.load_state_dict(take, strict=False)
        return sorted({k.split(".")[0] for k in take})

    def forward(self, xt, t, cont, f0c, loud, g, pad):
        mu = self.cproj(cont)
        x = self.inp(torch.cat([xt, mu], -1))
        x = x + self.f0p(f0c.transpose(1, 2)).transpose(1, 2) + self.loud(loud.transpose(1, 2)).transpose(1, 2)
        x = x + self.cmix(cont.transpose(1, 2)).transpose(1, 2)
        x = (x + sinus(xt.shape[1], self.d, xt.device).to(x.dtype)).masked_fill(pad[..., None], 0)
        if self.training and self.grl is not None:
            self._mu = (mu, pad)
        c = self.temb(t_embed(t, self.d).to(x.dtype)) + self.gemb(g)
        gs = F.silu(g)
        for i, b in enumerate(self.blocks):
            x = b(x, c, pad, None if self.bmod is None else self.bmod[i](gs))
        return self.out(self.norm(x)).masked_fill(pad[..., None], 0)

    def cond(self, body):
        if self.null is not None and self.training and self.cfg_drop > 0:
            m = (torch.rand(body.shape[0], 1, device=body.device) < self.cfg_drop).to(body.dtype)
            body = body * (1 - m) + self.null.to(body.dtype)[None] * m
        g = self.body(body)
        if self.art is not None:
            a = self._art
            if a is None:                                  # 입력 없음 = 상수 0 · 표시 0 (학습 때 15% 가 이 상태)
                a = torch.zeros(body.shape[0], ART_IN, device=body.device, dtype=body.dtype)
            g = g + self.art(a.to(body.dtype))
        return g

    def loss(self, x1, cont, f0c, loud, body, pad, band=None):
        g = self.cond(body)
        B = x1.shape[0]
        t = torch.rand(B, device=x1.device)
        x0 = torch.randn_like(x1)
        tt = t[:, None, None]
        xt = (1 - (1 - SIGMA) * tt) * x0 + tt * x1
        u = x1 - (1 - SIGMA) * x0
        v = self(xt, t, cont, f0c, loud, g, pad)
        m = (~pad)[..., None].float()
        e = (v.float() - u.float()) ** 2
        if band is not None:                       # 녹음마다 담긴 대역 아래만 (band: (B,) 텐서)
            bm = (torch.arange(NMEL, device=x1.device)[None, None] < band[:, None, None]).float()
            return (e * m * bm).sum() / (m * bm).sum()
        return (e * m).sum() / (m.sum() * NMEL)

    @torch.no_grad()
    def sample(self, cont, f0c, loud, body, pad, steps=16, temp=0.667, cfg=1.0, solver="euler", sway=0.0):
        """cfg: 몸 CFG 배율(1 = 끔). solver: euler | midpoint | heun. sway: 시간 그리드 초반 집중(-1.0~0.0, 0=균등)."""
        g = self.cond(body)
        use = self.null is not None and cfg != 1.0
        if use:
            gn = self.body(self.null[None].expand_as(body))
        x = torch.randn(*cont.shape[:2], NMEL, device=cont.device) * temp
        u = torch.linspace(0, 1, steps + 1, device=cont.device)
        if sway != 0.0:
            ts = (u + sway * (torch.cos(math.pi * 0.5 * u) - 1.0 + u)).clamp(0.0, 1.0)
            ts[0], ts[-1] = 0.0, 1.0
        else:
            ts = u
        B = cont.shape[0]

        def vel(xin, t_scalar):
            t = t_scalar.expand(B)
            if use:
                v2 = self(torch.cat([xin, xin]), torch.cat([t, t]), torch.cat([cont, cont]), torch.cat([f0c, f0c]),
                          torch.cat([loud, loud]), torch.cat([g, gn]), torch.cat([pad, pad]))
                return v2[B:] + cfg * (v2[:B] - v2[B:])
            return self(xin, t, cont, f0c, loud, g, pad)

        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v1 = vel(x, t0)
            if solver == "midpoint":
                xm = (x + 0.5 * dt * v1).masked_fill(pad[..., None], 0)
                v2 = vel(xm, t0 + 0.5 * dt)
                x = x + dt * v2
            elif solver == "heun" and i < steps - 1:
                xe = (x + dt * v1).masked_fill(pad[..., None], 0)
                v2 = vel(xe, t1)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1
        return x.masked_fill(pad[..., None], 0)


def cont_to_frames(cont, n):
    """(T50, C) → (n, C) 멜 프레임 수로 선형 보간"""
    x = torch.as_tensor(cont, dtype=torch.float32)
    return F.interpolate(x.T[None], size=n, mode="linear", align_corners=False)[0].T


def loudness(mel_log):
    """로그 멜(n,128) → (n,1) 프레임 크기 dB(최대 기준)/20"""
    m = torch.as_tensor(mel_log, dtype=torch.float32)
    db = 10 * torch.log10(torch.exp(2 * m).mean(1) + 1e-10)
    return ((db - db.max()).clamp(min=-60) / 20)[:, None]


def build(st, dev="cpu"):
    """체크포인트 dict(model, cfg) → SingVC. cfg 가 없으면 예전 구조."""
    m = SingVC(**(st.get("cfg") or {})).to(dev)
    m.load_state_dict(st["model"])
    return m


def load_ckpt(path, dev="cpu"):
    return build(torch.load(path, map_location=dev, weights_only=False), dev)


def from_unified(path, dev="cpu"):
    """통합 모델(tts2/ckpt/flow2_latest_<세대>.pt)에서 노래 커버 모델을 바로 만든다(사본 파일 없이).
    공유 멜 flow 본체 = P 의 mel.* · 노래 전용 입구 = S. 말하기 전용 층·음높이 flow 는 쓰지 않는다."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    if "S" not in st:
        raise ValueError(f"{os.path.basename(path)} 에 노래 입구가 없습니다(통합 전 세대)")
    P, S = st["P"], st["S"]
    gdim = S["gemb.weight"].shape[1] if "gemb.weight" in S else P["mel.gemb.weight"].shape[1]
    m = SingVC(gdim=gdim, body_mod=any(k.startswith("bmod.") for k in S), body_cfg="null" in S,
               artic=any(k.startswith("art.") for k in S))
    own = m.state_dict()
    sd = {k[4:]: v for k, v in P.items() if k.startswith("mel.") and k[4:] in own}
    sd.update({k: v for k, v in S.items() if k in own})
    m.load_state_dict(sd)                          # 빠진 층이 있으면 여기서 오류(엄격)
    return m.to(dev)


def resolve(spec, dev="cpu", ck_dir=None):
    """노래 모델 고르기. 'gen:v6b' = 통합 모델에서 바로(보코더도 그 세대) · 'singvc_….pt' = 예전 단독 노래 모델(보코더 sing).
    돌려줌: (모델, 보코더 세대)"""
    if spec.startswith("gen:"):
        g = spec[4:]
        from soma_flow.synthesis.checkpoints import p
        vg = g if os.path.exists(p("bigvgan_ft.pt", g)) else "v6b"        # 그 세대 보코더가 아직 없으면(v7 이어 학습 전) v6b 보코더
        if vg != g:
            print(f"   [보코더] {g} 보코더가 아직 없어 v6b 보코더로 대신 씀", flush=True)
        return from_unified(p("flow2_joint.pt", g) if os.path.exists(p("flow2_joint.pt", g)) else p("flow2_latest.pt", g), dev), vg
    path = spec if os.path.isabs(spec) else os.path.join(ck_dir or SING_CKPT_DIR, spec)
    return load_ckpt(path, dev), "sing"
