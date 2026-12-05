"""SOMA Flow 말하기 합성: 문장 → Speaker → flow 디코더 → BigVGAN → 파형.

기본 음색 = 학습 데이터 전체 평균 몸 벡터(center, bnorm[0], 정규화 후 z=0, 기본 음높이 ~233Hz) · 음역 고정 해제(REGISTER_HZ=None).
예전 기준 프리셋(default_body='soma')은 여성 화자 40명 평균에서 성도 11.5cm·340Hz로 설계한 soma_body.json 및 SOMA_REGISTER_HZ(285Hz)를 쓴다.
학습 범위를 크게 벗어나면 소리가 망가지므로 정규화 값을 ±CLAMP 로 묶는다."""
import json
import os
from soma_flow.paths import REPO_ROOT, CKPT_DIR, workdir
import os

import numpy as np
import torch

from soma_flow.text.korean import to_ids_ex
from soma_flow.models.acoustic import EMO, STYLE, Speaker2
from soma_flow.models.vocoder import mel as to_mel, vocode

HERE = workdir("speech")
CK = CKPT_DIR
SOMA_BODY = os.path.join(HERE, "soma_body.json")
CLAMP = 2.5
SHARPEN_GAIN = [1.0, 1.0, 1.37, 1.5]
TIMBRE_LOCK = 0.0      # 음색 고정 세기(0=끔). 감정·억양으로 흔들리는 공명 포락선을 소마 기준 포락선 쪽으로 당긴다(음높이·억양은 그대로)
REGISTER_HZ = None        # 기본값: 음역 고정 해제 (학습 평균 몸 벡터 ~233Hz 기준, 개입·조절 시 음높이 왜곡 방지)
SOMA_REGISTER_HZ = 285.0  # 예전 소마 프리셋 전용 기본 음역(애니체·중립 문장 중앙값 실측)
REGISTER_KEEP = 0.2    # 감정에 따른 음역 이동 중 남길 비율(1=그대로, 0=항상 같은 높이)
REGISTER_MAX_ST = 2.0
ANATOMY = None         # 몸 치수(tts2/anatomy.py). None 이면 끔  # 그래도 기본 음역에서 벗어날 수 있는 최대 반음
TIMBRE_REF_LINES = ["안녕하세요, 저는 소마예요.", "오늘은 같이 게임 해 볼 거예요.", "채팅 고마워, 다들 밥은 먹었어?",
                    "이거 진짜 재밌다, 한 번 더 해 볼까?", "내일도 같이 놀자, 알았지?", "음, 뭐부터 할까?", "그니까, 내 말이 그 말이야.",
                    "우리 같이 사진 찍어요.", "고양이가 너무 귀여워요.", "오늘 날씨가 정말 좋네요.", "잠깐만, 이거 뭐야?", "괜찮아, 다시 해 보자."]


def timbre_anchor(m, voiced, ref, alpha, lo=14):
    """m: (128,F) 로그 멜. 유성 구간 평균 포락선을 ref 쪽으로 alpha 만큼 당긴다.
       주파수 방향으로 넓게 평활한 차이만 쓰므로 배음(음높이)은 건드리지 않고 공명(음색)만 맞춘다. 전체 크기는 그대로."""
    import torch.nn.functional as F
    v = torch.as_tensor(np.asarray(voiced[:m.shape[1]], bool), device=m.device)
    if alpha <= 0 or v.sum() < 10:
        return m
    d = torch.as_tensor(ref, device=m.device, dtype=m.dtype) - m[:, v].mean(1)
    d = F.avg_pool1d(F.pad(d[None, None], (7, 7), mode="replicate"), 15, 1)[0, 0]
    ramp = torch.clamp((torch.arange(128, device=m.device) - lo) / 10., 0, 1)
    d = (d - (d * ramp).sum() / ramp.sum()).clamp(-.6, .6) * ramp       # 크기 보정은 빼고 모양만, ±약 5dB
    vm = F.avg_pool1d(F.pad(v.float()[None, None], (2, 2), mode="replicate"), 5, 1)[0, 0]
    return m + alpha * d[:, None] * vm[None]     # 멜 대역별 배음 선명화 배율(사람/소마 측정값)
SOMA_LINES = ["안녕하세요, 저는 소마예요.", "오늘 날씨가 정말 좋네요.", "아이 우유 오이 이모 아빠 엄마",
             "바다 나비 하나 사과 포도", "같이 놀이터에 갈래?", "고마워, 정말 행복해!", "이 노래를 들어 보세요."]


def center_body_raw(bnorm):
    """학습 데이터 전체 평균 몸 벡터 (258차원, 정규화 후 정확히 z=0, 기본 음높이 ~233Hz)."""
    b0 = bnorm[0]
    return (b0.detach().cpu().numpy() if hasattr(b0, "detach") else np.asarray(b0)).astype(np.float32)


def soma_body_raw(dev="cpu"):
    if os.path.exists(SOMA_BODY):
        return np.array(json.load(open(SOMA_BODY))["vec"], np.float32)
    import sys
    import pyworld as pw
    import torchaudio
    sys.path.insert(0, REPO_ROOT)
    from soma_flow.physics import gestures as GE
    from soma_flow.data.audio_spec import FP, body_vec
    p, body = GE.load_params()
    M, L = [], []
    for t in SOMA_LINES:
        y, _ = GE.render(t, p, body, seed=1)
        with torch.inference_mode():
            m = to_mel(torch.from_numpy(y).to(dev)[None])[0].T.cpu().numpy()
        x = torchaudio.functional.resample(torch.from_numpy(y.astype(np.float64)), 44100, 16000).numpy()
        f0, tt = pw.dio(x, 16000, f0_floor=65, f0_ceil=1000, frame_period=FP)
        f0 = pw.stonemask(x, f0, tt, 16000)
        n = min(len(m), len(f0)); v = f0[:n] > 1
        M.append(m[:n][v]); L.append(np.log(f0[:n][v]))
    vec = body_vec(np.concatenate(M), np.concatenate(L))
    json.dump({"vec": vec.tolist(), "body": body}, open(SOMA_BODY, "w"))
    return vec


IPA_LANGS_NATIVE = ("ko", "ja", "en", "mixed")


def ipa_extra(text, dev, lang=None):
    """한·일·영 밖의 언어(베트남어·태국어·중국어 등): soma_flow.text.ipa 소리 특징으로 (ids, pos, stretch, extra)."""
    from soma_flow.text.ipa import KIND_BOUND, guess_lang, tokens
    from soma_flow.text.korean import ID
    lang = lang or guess_lang(text)
    if lang in IPA_LANGS_NATIVE:
        return None
    tk = tokens(text, lang)
    ids, kind, known = [], [], []
    for t in tk:
        if t["kind"] == KIND_BOUND and t["ipa"] in ID:
            ids.append(ID[t["ipa"]]); known.append(1.)
        else:
            ids.append(ID["_"]); known.append(0.)
        kind.append(int(t["kind"]))
    feat = torch.tensor(np.stack([t["feat"] for t in tk])[None], device=dev)
    extra = (feat, torch.tensor([kind], device=dev), torch.tensor([known], device=dev))
    return ids, [list(t["pos"]) for t in tk], [float(t["stretch"]) for t in tk], extra


def _cond_tensors(text, emo, inten, style, dev, lang=None):
    ip = ipa_extra(text, dev, lang)
    if ip is not None:
        ids, pos, stch, _ = ip
    else:
        ids, pos, stch = to_ids_ex(text)
    e = EMO.get(emo, 0) if isinstance(emo, str) else int(emo)          # 모르는 감정 이름은 중립
    st = STYLE.get(style, 1) if isinstance(style, str) else int(style)
    return (torch.tensor([ids], device=dev), torch.tensor([pos], device=dev, dtype=torch.float32),
            torch.tensor([e], device=dev), torch.tensor([int(inten)], device=dev), torch.tensor([st], device=dev),
            torch.tensor([stch], device=dev, dtype=torch.float32))


@torch.inference_mode()
def synth_with(M, mnorm, bnorm, text, emo=0, inten=0, style=2, dev="cuda:0", body_raw=None, speed=1.0,
               p_shift=0., p_scale=1., e_shift=0., flow=None, nfe=16, temp=0.667, clean=True, dur_flow=None,
               dur_temp=0.8, pitch_temp=0.5, pitch_range=1.0, sharpen=True, timbre_ref=None,
               timbre_lock=TIMBRE_LOCK, _collect=None, register_hz=None, register_keep=1.0,
               register_max_st=2.0, anatomy="default", lang=None):
    """학습 중 점검과 실제 합성이 같이 쓰는 함수. body_raw=None 이면 학습 데이터 평균 몸(bnorm[0]), 'soma' 이면 소마 몸.
    lang: None 이면 글자로 짐작. 한·일·영 밖의 언어는 소리 특징(Speaker3)으로 읽는다."""
    mdev = next(M.parameters()).device
    ip = ipa_extra(text, mdev, lang) if hasattr(M, "feat") else None
    M._extra = ip[3] if ip else None
    try:
        return _synth_with(M, mnorm, bnorm, text, emo, inten, style, dev, body_raw, speed, p_shift, p_scale, e_shift,
                           flow, nfe, temp, clean, dur_flow, dur_temp, pitch_temp, pitch_range, sharpen, timbre_ref,
                           timbre_lock, _collect, register_hz, register_keep, register_max_st, anatomy, lang)
    finally:
        M._extra = None


def _synth_with(M, mnorm, bnorm, text, emo, inten, style, dev, body_raw, speed, p_shift, p_scale, e_shift, flow, nfe,
                temp, clean, dur_flow, dur_temp, pitch_temp, pitch_range, sharpen, timbre_ref, timbre_lock, _collect,
                register_hz, register_keep, register_max_st, anatomy, lang):
    mdev = next(M.parameters()).device
    if body_raw is None or (isinstance(body_raw, str) and body_raw in ("center", "mean")):
        braw = center_body_raw(bnorm)
    elif isinstance(body_raw, str) and body_raw == "soma":
        braw = soma_body_raw(str(mdev))
    else:
        braw = body_raw
    b = ((torch.as_tensor(braw, device=mdev, dtype=torch.float32) - bnorm[0].to(mdev)) / bnorm[1].to(mdev)).clamp(-CLAMP, CLAMP)[None]
    ids, pos, e, it, st, stch = _cond_tensors(text, emo, inten, style, mdev, lang)
    from soma_flow.models.flow_mel import FlowPair, base_infer2, clean_silence
    an = ANATOMY if anatomy == "default" else anatomy
    if an and register_hz:                  # 몸이 작으면: 모델은 '몸 배율'만큼 낮게 그리고, 아래에서 멜 전체를 위로 옮긴다
        from soma_flow.synthesis.anatomy_warp import scale_all as _sa
        register_hz = register_hz / _sa(an)
    if flow is None:
        y, _ = M.infer(ids, pos, b, e, it, st, speed, p_shift, p_scale, e_shift)
    elif isinstance(flow, FlowPair):        # v2: 음높이 곡선을 먼저 그리고, 그 곡선에 맞춰 멜을 그린다
        mu, h, g, pad, kind, inp = base_infer2(M, ids, pos, b, e, it, st, speed, p_shift, p_scale, e_shift,
                                               dur_flow=dur_flow, stretch=stch, dur_temp=dur_temp)
        y, f0v = flow.sample(mu, h, g, pad, kind, inp, nfe, temp, pitch_temp=pitch_temp, pitch_range=pitch_range,
                              register_hz=register_hz, register_keep=register_keep, register_max_st=register_max_st)
        if sharpen:                         # 5kHz 위 흐린 배음을 사람 수준 선명도로(lab_sharp: 발음 오류 0.226→0.185, 사람다움 유지)
            from soma_flow.data.lab_sharp import sharpen as _sh
            mm = (y[0].float() * mnorm[1].to(mdev) + mnorm[0].to(mdev)).T
            mm = _sh(mm, (f0v[0] > 1).cpu().numpy(), SHARPEN_GAIN)
            y = ((mm.T - mnorm[0].to(mdev)) / mnorm[1].to(mdev))[None]
        voiced = (f0v[0] > 1).cpu().numpy()
    else:                                   # v1 flow matching 디코더: 뭉개진 멜 대신 선명한 멜
        from soma_flow.models.flow import base_infer
        mu, h, g, pad = base_infer(M, ids, pos, b, e, it, st, speed, p_shift, p_scale, e_shift)
        y = flow.sample(mu, h, g, pad, nfe, temp)
    m = (y[0].float() * mnorm[1].to(mdev) + mnorm[0].to(mdev)).T
    if isinstance(flow, FlowPair):
        if _collect is not None:
            _collect.append(m[:, torch.as_tensor(voiced[:m.shape[1]], device=m.device)].detach())
        if timbre_ref is not None:
            m = timbre_anchor(m, voiced, timbre_ref, timbre_lock)
    if an and isinstance(flow, FlowPair):      # 몸 치수에 맞춰 멜 전체를 옮긴다 — tts2/anatomy.py
        from soma_flow.synthesis.anatomy_warp import apply_full as _anat
        m = _anat(m, voiced, an)
    w = vocode(m, dev)
    if clean:                               # 쉬는 구간·말 끝의 잔여 잡음(지직)을 깨끗한 무음으로
        w = clean_silence(w)
    return (w / max(1e-4, float(np.abs(w).max())) * .9).astype(np.float32)


class Voice:
    """방송·연구실에서 쓰는 소마 목소리."""

    def __init__(self, dev=None, ckpt="latest.pt", default_body="center"):
        self.dev = dev or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.default_body = default_body
        cp = os.path.join(CK, ckpt)
        if not os.path.exists(cp):           # 처음 읽는 값은 아래에서 세대 기반 파일로 덮어쓴다 → 없으면 기반 파일로 시작
            from soma_flow.synthesis.checkpoints import base as _base
            cp = _base() if os.path.exists(_base()) else os.path.join(CK, "base_for_flow.pt")
        s = torch.load(cp, map_location=self.dev, weights_only=False)
        if s.get("arch") == "v7" or "pros.inp.weight" in s.get("M", {}):
            from soma_flow.models.speaker_core import Speaker7
            self.M = (__import__("soma_flow.models.speaker", fromlist=["Speaker8"]).Speaker8 if s.get("cfg", {}).get("v8") else Speaker7)(**s.get("cfg", {})).to(self.dev).eval(); self.M.load_state_dict(s["M"])
        else:
            self.M = Speaker2().to(self.dev).eval(); self.M.load_state_dict(s["M"])
        self.mnorm, self.bnorm, self.step = s["mnorm"], s["bnorm"], s["step"]
        self.flow = None
        self.laugh_token = False
        self.nv_tokens = False
        self._ctx_state = None
        self._prev_text = None
        self.emo7, self.langs = False, ["ko"]
        from soma_flow.synthesis.checkpoints import p as _p
        fp2, fp = _p("flow2_latest.pt"), os.path.join(CK, "flow_latest.pt")
        if os.path.exists(_p("flow2_joint.pt")):          # 보코더와 이어 학습한 flow 가 있으면 그것을(v7)
            fp2 = _p("flow2_joint.pt")
        if os.path.exists(fp2):                # v2(음높이 곡선 + 경계) 우선
            from soma_flow.models.flow_mel import FlowPair
            fs = torch.load(fp2, map_location=self.dev)
            b = torch.load(fs.get("base", os.path.join(CK, "base_for_flow.pt")), map_location=self.dev, weights_only=False)
            self.v7 = b.get("arch") == "v7"
            if self.v7:                                        # v7: 512차원 말하는 법 + 확률적 운율 flow (tts4)
                from soma_flow.models.speaker_core import Speaker7, make_flowpair
                self.M = (__import__("soma_flow.models.speaker", fromlist=["Speaker8"]).Speaker8 if b.get("cfg", {}).get("v8") else Speaker7)(**b.get("cfg", {})).to(self.dev).eval()
            self.M.load_state_dict(b["M"]); self.mnorm, self.bnorm, self.step = b["mnorm"], b["bnorm"], b["step"]
            self.flow = (make_flowpair(self.M.d) if self.v7 else FlowPair()).to(self.dev).eval()
            self.flow.load_state_dict(fs["P"]); self.flow_step = fs["step"]
            self.laugh_token = bool(b.get("kspon_steps"))     # 구어(웃음 섞인 대화)를 배운 세대만 문장 속 웃음을 모델이 직접 낸다
            self.laugh_token = self.laugh_token or bool(b.get("v5_steps"))
            self.laugh_token = self.laugh_token or bool(b.get("v6_steps"))     # v6·v6a 도 구어(웃음 기호 포함)를 배웠다
            self.nv_tokens = bool(b.get("nv_tokens"))                          # v6b~: [숨]·[음]·[킥킥]·[한숨] 도 직접 낸다
            self.emo7 = bool(b.get("emo7"))                 # v5: 놀람·두려움·애교를 실제로 배운 세대
            self.langs = b.get("langs", ["ko"])
            self._ctx_state = b.get("ctx")                     # 문맥 입력(문장 뜻·앞 문장)을 배운 세대
        self.dur_flow = None
        dp = _p("dur_latest.pt")
        if getattr(self, "v7", False):                      # v7: 길이·음높이·세기를 한 번에 그리는 운율 flow
            from soma_flow.models.speaker_core import ProsodySampler
            if hasattr(self.M, "with_note"):                  # V8: A3(인코더와 같은 음소 종류)·음표 입구를 쓰는 전용 sampler
                from soma_flow.models.speaker import ProsodySampler8 as ProsodySampler
            self.dur_flow = ProsodySampler(self.M); self.dur_step = self.step
        elif os.path.exists(dp) and os.path.exists(fp2):   # 확률적 리듬(말할 때마다 빠르기·쉼이 자연스럽게 달라짐)
            from soma_flow.models.flow_mel import DurFlow
            ds = torch.load(dp, map_location=self.dev)
            self.dur_flow = DurFlow().to(self.dev).eval(); self.dur_flow.load_state_dict(ds["D"]); self.dur_step = ds["step"]
        if self.flow is None and os.path.exists(fp):                 # flow 디코더가 있으면 그것과 짝인 말하는 법 모델(고정본)을 쓴다
            from soma_flow.models.flow import FlowDecoder
            fs = torch.load(fp, map_location=self.dev)
            b = torch.load(fs.get("base", os.path.join(CK, "base_for_flow.pt")), map_location=self.dev)
            self.M.load_state_dict(b["M"]); self.mnorm, self.bnorm, self.step = b["mnorm"], b["bnorm"], b["step"]
            self.flow = FlowDecoder().to(self.dev).eval(); self.flow.load_state_dict(fs["F"]); self.flow_step = fs["step"]

    def set_context(self, text, prev=None):
        """문장 뜻과 앞 문장(없으면 지난번에 말한 문장)을 조건으로 넣는다. 문맥을 배운 세대에서만 동작."""
        if getattr(self, "v7", False):                      # v7: 문맥 입구가 모델 안에 있다
            from soma_flow.models import context_embed as CXM
            if getattr(self, "_ctx_enc", None) is None:
                self._ctx_enc = CXM.Encoder(self.dev)
            prev = self._prev_text if prev is None else prev
            E = self._ctx_enc.encode([text] + ([prev] if prev else []))
            cur = torch.from_numpy(E[0].astype(np.float32))
            prv = torch.from_numpy(E[1].astype(np.float32)) if prev else torch.zeros_like(cur)
            self.M._ctx = torch.cat([cur, prv, torch.tensor([1.0 if prev else 0.0])])[None].to(self.dev)
            self._prev_text = text
            return
        if self._ctx_state is None:
            return
        import torch.nn as nn
        from soma_flow.models.acoustic import D as DM
        from soma_flow.models import context_embed as CXM
        if getattr(self, "_ctxp", None) is None:
            self._ctxp = nn.Sequential(nn.Linear(2 * CXM.DIM + 1, DM), nn.SiLU(), nn.Linear(DM, DM)).to(self.dev).eval()
            self._ctxp.load_state_dict(self._ctx_state)
            self._ctx_enc = CXM.Encoder(self.dev)
            self.M._ctx = None
            _c = self.M.cond
            self.M.cond = lambda b_, e_, i_, s_: (lambda g_: g_ if self.M._ctx is None else g_ + self._ctxp(self.M._ctx.to(g_.dtype)))(_c(b_, e_, i_, s_))
        prev = self._prev_text if prev is None else prev
        E = self._ctx_enc.encode([text] + ([prev] if prev else []))
        cur = torch.from_numpy(E[0].astype(np.float32))
        prv = torch.from_numpy(E[1].astype(np.float32)) if prev else torch.zeros_like(cur)
        self.M._ctx = torch.cat([cur, prv, torch.tensor([1.0 if prev else 0.0])])[None].to(self.dev)
        self._prev_text = text

    def set_controls(self, ctl=None, ckpt=None):
        """목소리 조절값(soma_flow.models.controls.KEYS, 실제 단위)을 지정한다. 빠진 값은 '지정 안 함'.
        예: voice.set_controls(dict(pitch_hz=120, hnr=8, vtl=17.5, breathy=0.7)).  None 이면 끈다.
        조절값을 함께 학습한 체크포인트(ctl 항목 있음)에서만 동작한다."""
        if getattr(self, "v7", False) and getattr(self, "_ctl_keys", None) is None:   # v7: 조절값 입구가 모델 안에 있다
            from soma_flow.synthesis.checkpoints import base as _base
            s = torch.load(_base(), map_location=self.dev, weights_only=False)
            self._ctl_keys = list(s["ctl_keys"])
            self._ctl_ms = (s["ctl_mean"].to(self.dev), s["ctl_std"].to(self.dev))
            self._ctl_net = "v7"
        if getattr(self, "_ctl_net", None) is None:
            import torch.nn as nn
            from soma_flow.models.acoustic import D as DM
            if ckpt is None:
                from soma_flow.synthesis.checkpoints import base as _base
                ckpt = os.path.basename(_base())
            s = torch.load(os.path.join(CK, ckpt), map_location=self.dev, weights_only=False)
            if "ctl" not in s:
                raise RuntimeError(f"{ckpt} 에는 조절값 입력이 없습니다(조절값 학습 전 모델)")
            self._ctl_keys = list(s["ctl_keys"]); n = len(self._ctl_keys)
            self._ctl_net = nn.Sequential(nn.Linear(2 * n, DM), nn.SiLU(), nn.Linear(DM, DM)).to(self.dev).eval()
            self._ctl_net.load_state_dict(s["ctl"])
            self._ctl_ms = (s["ctl_mean"].to(self.dev), s["ctl_std"].to(self.dev))
            self._ctl_vec = None
            base_cond = self.M.cond

            def cond(body, emo, inten, style):
                g = base_cond(body, emo, inten, style)
                if self._ctl_vec is None:
                    return g
                return g + self._ctl_net(self._ctl_vec.to(g.dtype)).expand(g.shape[0], -1)

            self.M.cond = cond
        if not ctl:
            self._ctl_vec = None
            if getattr(self, "v7", False):
                self.M._ctl = None
            return
        ctl = dict(ctl)
        if "pitch_hz" in ctl:
            ctl["pitch"] = float(np.log(ctl.pop("pitch_hz")))
        n = len(self._ctl_keys)
        v = torch.zeros(1, n, device=self.dev); m = torch.zeros_like(v)
        for k, x in ctl.items():
            j = self._ctl_keys.index(k)
            v[0, j] = ((x - self._ctl_ms[0][j]) / self._ctl_ms[1][j]).clamp(-4, 4); m[0, j] = 1
        self._ctl_vec = torch.cat([v * m, m], 1)
        if getattr(self, "v7", False):
            self.M._ctl = self._ctl_vec

    def timbre_ref(self):
        """소마 기준 음색: 애니체·중립으로 여러 문장을 말해 본 유성 구간 평균 포락선(세대별로 저장)."""
        if getattr(self, "_tref", None) is not None:
            return self._tref
        from soma_flow.synthesis.checkpoints import p as _p
        path = _p("soma_timbre.json")
        if os.path.exists(path):
            d = json.load(open(path))
            if d.get("flow_step") == getattr(self, "flow_step", None):
                self._tref = np.array(d["ref"], np.float32); return self._tref
        acc = []
        for i, t in enumerate(TIMBRE_REF_LINES):
            torch.manual_seed(1000 + i)
            synth_with(self.M, self.mnorm, self.bnorm, t, "neutral", 1, "anime", self.dev, flow=self.flow, dur_flow=self.dur_flow,
                       dur_temp=.6, pitch_temp=.8, pitch_range=1.6, _collect=acc)
        self._tref = torch.cat(acc, 1).mean(1).float().cpu().numpy()
        json.dump({"ref": self._tref.tolist(), "flow_step": getattr(self, "flow_step", None)}, open(path, "w"))
        return self._tref

    # 방송 말투 기본값: 애니체(저자 선택) 말투 + 확률적 리듬 + 살아 있는 억양(음높이 곡선 온도↑)
    def center_body(self):
        return center_body_raw(self.bnorm)

    def synth(self, text, emotion="neutral", intensity=1, style="anime", speed=1.0, pitch=0., expressive=1.0, energy=0.,
              dur_temp=0.6, pitch_temp=0.8, pitch_range=1.6, lang=None,
              register_hz="default", register_keep=None, register_max_st=None, split=True, nv=True, use_ctx=True, body_raw=None):
        """lang: 'vi'·'th'·'cmn'·'fr-fr' 등. None 이면 글자로 짐작(한·일·영·한자·태국 문자·키릴 문자 …).
        긴 글은 문장 단위(약 7초 이하)로 나눠 말하고 쉼을 두고 잇는다(모델은 13초 안쪽 문장으로만 배웠다).
        body_raw=None 이면 self.default_body(기본 'center'=학습 평균 몸)를 사용.
        register_hz='default' 이면 기본값(center: None=음역 고정 해제, soma: 285Hz)을 사용."""
        from soma_flow.models.acoustic import EMO7
        if split and not getattr(self, "_in_split", False):
            from soma_flow.text.korean import split_long
            pieces = split_long(text)
            if len(pieces) > 1:
                self._in_split = True
                try:
                    out = []
                    for k, (pc, pause) in enumerate(pieces):
                        y = self.synth(pc, emotion, intensity, style, speed, pitch, expressive, energy, dur_temp, pitch_temp,
                                       pitch_range, lang, register_hz=register_hz, register_keep=register_keep,
                                       register_max_st=register_max_st, split=False, nv=nv, use_ctx=use_ctx, body_raw=body_raw)
                        y = np.asarray(y[0] if isinstance(y, tuple) else y, np.float32)
                        out += [y, np.zeros(int(pause * 44100) if k < len(pieces) - 1 else 0, np.float32)]
                    y = np.concatenate(out)
                    return y / max(1e-4, float(np.abs(y).max())) * .9
                finally:
                    self._in_split = False
        text = self.readable(text)
        prev_ctx = getattr(self.M, "_ctx", None)
        if use_ctx:
            self.set_context(text)
        else:
            self.M._ctx = None
        if nv and self.nv_tokens:                                   # 'ㅋㅋ'·'히히'·'하아'·'음…' → 비언어 기호(배운 세대만)
            from soma_flow.text.korean import nv_auto
            text = nv_auto(text)
        e = (emotion or "neutral").lower()
        e = EMO7[e] if self.emo7 and e in EMO7 else e         # 예전 세대는 감정 4종(이름 → 예전 번호)
        use_soma = self.default_body == "soma" and body_raw is None
        default_reg = (SOMA_REGISTER_HZ if use_soma else REGISTER_HZ)
        reg_hz = (default_reg if (default_reg is not None and REGISTER_KEEP < 1) else None) if register_hz == "default" else register_hz
        reg_keep = REGISTER_KEEP if register_keep is None else register_keep
        reg_max_st = REGISTER_MAX_ST if register_max_st is None else register_max_st
        braw = ("soma" if use_soma else body_raw)
        try:
            return synth_with(self.M, self.mnorm, self.bnorm, text, e, intensity, style, self.dev, body_raw=braw,
                              speed=speed, p_shift=pitch, p_scale=expressive, e_shift=energy, flow=self.flow,
                              dur_flow=self.dur_flow, dur_temp=dur_temp, pitch_temp=pitch_temp, pitch_range=pitch_range,
                              timbre_ref=self.timbre_ref() if self.flow is not None and TIMBRE_LOCK > 0 else None,
                              timbre_lock=TIMBRE_LOCK, register_hz=reg_hz,
                              register_keep=reg_keep, register_max_st=reg_max_st, lang=lang)
        finally:
            if not use_ctx:
                self.M._ctx = prev_ctx

    def readable(self, text):
        """영어를 배우지 않은 세대는 영어 낱말·기호를 한글 소리로 바꿔 읽는다(GPT → 지피티, 100% → 100퍼센트)."""
        if "en" in (self.langs or []):
            return text
        from soma_flow.text.readable import to_hangul
        return to_hangul(text)

    def synth_best(self, text, n=6, ears_dev=None, target_cer=0.0, budget=None, **kw):
        """여러 번 말해 보고(리듬·억양이 매번 조금씩 다름) 귀(Whisper)가 문장 그대로 알아듣는 것을 고른다.
           오류율이 target_cer 이하인 후보가 나오면 바로 멈춘다. 같은 오류율이면 사람다움(UTMOS)이 높은 쪽.
           budget(초)을 주면 다음 시도가 그 시간을 넘길 것 같을 때 그만두고 그때까지 가장 나은 것을 쓴다(방송 지연 상한).
           고른 결과는 self.last_pick 에 남긴다(시도 수, 오류율, 받아쓴 문장, 걸린 시간)."""
        import random
        import re
        import time
        from soma_flow.text.korean import spoken
        from soma_flow.evaluation.judge import judge
        text = self.readable(text)
        t_start = time.time()
        laugh = re.compile(r"(?:[하흐헤호히크키킥][하흐헤호히크키킥]+)")
        same = lambda x: x.replace("의", "에")       # 표준 발음: 조사 '의'는 [에]로 발음해도 된다 → 같은 소리로 본다
        from soma_flow.text.korean import lang_of
        t0 = text.replace("[웃음]", " ")
        ko = lang_of(t0) == "ko"
        ref = same(laugh.sub("", spoken(t0)[0])) if ko else t0      # 웃음 기호는 받아쓰기 기준에서 뺀다
        # 귀는 "지피티"·"백 퍼센트"를 "GPT"·"100%" 로 받아쓰곤 한다 → 받아쓴 문장도 같은 방식으로 한글 소리로 바꿔 견준다
        from soma_flow.text.readable import to_hangul
        heard_norm = (lambda x: spoken(to_hangul(x))[0]) if ko else (lambda x: x)
        best, tries = None, []
        for k in range(n):
            if k and budget and (time.time() - t_start) * (k + 1) / k > budget:
                break                                  # 한 번 더 하면 상한을 넘는다 → 지금까지 중 가장 나은 것으로
            torch.manual_seed(random.randrange(1 << 30))
            w = self.synth(text, **kw)
            r = judge([w], [ref], ears_dev or self.dev, clarity=False)
            hyp = same(laugh.sub("", heard_norm(r["heard"][0])))
            from soma_flow.evaluation.judge import _cer
            cer = _cer(ref, hyp)
            tries.append(dict(cer=round(cer, 3), mos=round(r["mos"][0], 2), heard=r["heard"][0]))
            if best is None or (cer, -r["mos"][0]) < (best[0], -best[1]):
                best = (cer, r["mos"][0], w)
            if cer <= target_cer:
                break
        self.last_pick = dict(tries=tries, cer=round(best[0], 3), mos=round(best[1], 2), secs=round(time.time() - t_start, 2))
        return best[2]


if __name__ == "__main__":
    import sys
    import soundfile as sf
    v = Voice()
    t = sys.argv[1] if len(sys.argv) > 1 else "안녕하세요, 저는 소마예요."
    emo = sys.argv[2] if len(sys.argv) > 2 else "neutral"
    sf.write(os.path.join(HERE, "say.wav"), v.synth(t, emo), 44100)
    print("저장:", os.path.join(HERE, "say.wav"), "단계", v.step)
