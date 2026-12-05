"""신경망 목소리 v2(tts2/) 테스트용 래퍼.

soma_flow.synthesis.infer.synth_with 와 같은 흐름(말하는 법 모델 → 리듬 flow → 음높이 flow → 멜 flow → 배음 선명화 → BigVGAN → 무음 정리)을
그대로 따르되, 모듈 상수로 고정돼 있던 값(배음 선명화 배율, 몸 벡터 정규화 범위, 음역 고정, 음색 고정, 무음 기준)과
몸 벡터 자체(공명 배율 · 기본 음높이 · 음높이 흔들림 · 학습 화자 벡터)를 모두 바깥에서 바꿀 수 있게 한다.
모델은 '불러오기'를 눌렀을 때만 GPU 에 올린다(학습 중인 GPU 를 함부로 차지하지 않게)."""
import gc
import os
from soma_flow.paths import REPO_ROOT, CKPT_DIR, workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import glob
import json
import os
import random
import re
import threading
import time

import numpy as np
import os

HERE = workdir("studio")
ROOT = REPO_ROOT
TTS2 = workdir("speech")
CK = CKPT_DIR
from soma_flow.data.audio_spec import SPEECH_DIR
BODY_VECTORS = os.path.join(SPEECH_DIR, "body_vectors.json")
BASE_NPY = os.path.join(TTS2, 'cute', 'base.npy')

EMOTIONS = [('neutral', '중립'), ('happy', '기쁨'), ('sad', '슬픔'), ('angry', '화남')]
STYLES = [('anime', '애니체'), ('talk', '대화체'), ('read', '낭독체'), ('kind', '친절체'), ('other', '기타')]


def gpus():
    """GPU 목록과 남은 메모리. nvidia-smi 로 읽어 서버가 쓸데없이 CUDA 메모리를 잡지 않게 한다."""
    try:
        import subprocess
        r = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.free,memory.total', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=5, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        out = []
        for line in r.stdout.strip().splitlines():
            i, name, free, total = [x.strip() for x in line.split(',')]
            out.append(dict(id=f'cuda:{i}', name=name, free_mb=int(free), total_mb=int(total)))
        if out:
            return out
    except Exception:
        pass
    try:
        import torch
        out = []
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            out.append(dict(id=f'cuda:{i}', name=torch.cuda.get_device_name(i), free_mb=int(free / 2 ** 20), total_mb=int(total / 2 ** 20)))
        return out
    except Exception:
        return []


def best_device():
    g = gpus()
    if not g:
        return 'cpu'
    g.sort(key=lambda x: -x['free_mb'])
    return g[0]['id'] if g[0]['free_mb'] > 2500 else 'cpu'


def generations():
    """체크포인트 세대 목록 (''=현재 기본, 'v3' …)"""
    gens = {''}
    from soma_flow.synthesis.checkpoints import p as _p
    for f in glob.glob(os.path.join(CK, 'flow2_latest_*.pt')):
        g = os.path.basename(f)[len('flow2_latest_'):-3]
        # 학습이 끝나지 않은 세대(보코더 추가 학습·리듬 모델이 아직 없음)는 목록에 넣지 않는다.
        # 그런 세대는 원래 BigVGAN 으로 소리를 내서 지직거리고, 리듬도 평평해진다.
        if os.path.exists(_p('bigvgan_ft.pt', g)) and (os.path.exists(_p('dur_latest.pt', g)) or os.path.exists(_p('flow2_joint.pt', g))):   # v7~: 리듬은 말하는 법 모델 안의 운율 flow
            gens.add(g)
    active = ''
    try:
        active = json.load(open(os.path.join(CK, 'active.json'), encoding='utf-8')).get('gen', '')
    except Exception:
        pass
    return sorted(gens), active


class Neural:
    def __init__(self):
        self.lock = threading.RLock()
        self.v = None              # soma_flow.synthesis.infer.Voice
        self.dev = None
        self.gen = None
        self.info = {}
        self._base = None
        self._center = None
        self._spk = None
        self._tref = None
        self._talker = None
        self.loading = False

    # ── 불러오기 / 내리기 ──
    def status(self):
        gens, active = generations()
        return dict(loaded=self.v is not None, loading=self.loading, dev=self.dev, gen=self.gen, info=self.info,
                    gens=gens, active_gen=active, gpus=gpus(), best=best_device(),
                    emotions=EMOTIONS, styles=STYLES, has_speakers=os.path.exists(BODY_VECTORS),
                    has_bank=os.path.exists(os.path.join(TTS2, 'nonverbal', 'laugh.json')))

    def load(self, dev=None, gen=''):
        with self.lock:
            self.loading = True
            try:
                self.unload()
                os.environ['LUNA_GEN'] = gen or ''
                import torch
                import soma_flow.models.vocoder as V
                V._m.clear()
                import soma_flow.data.nonverbal as NV
                from soma_flow.synthesis.checkpoints import bank
                NV.BANK = bank()
                from soma_flow.synthesis.infer import Voice
                dev = dev or best_device()
                t = time.time()
                self.v = Voice(dev)
                self.dev, self.gen = dev, gen or ''
                # 보코더도 미리 올려 첫 합성 지연을 줄인다
                V.model(dev)
                self.info = dict(step=int(self.v.step), flow=type(self.v.flow).__name__ if self.v.flow is not None else '없음(회귀 디코더)',
                                 flow_step=getattr(self.v, 'flow_step', None), dur_flow=self.v.dur_flow is not None,
                                 dur_step=getattr(self.v, 'dur_step', None), load_s=round(time.time() - t, 1),
                                 vocoder_ft=os.path.exists(__import__('soma_flow.synthesis.checkpoints', fromlist=['p']).p('bigvgan_ft.pt')))
                self._tref = None
                self._talker = None
                return self.status()
            finally:
                self.loading = False

    def unload(self):
        with self.lock:
            self.v = None
            self._talker = None
            self._tref = None
            try:
                import torch
                import soma_flow.models.vocoder as V
                V._m.clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            self.info = {}
            self.dev = None

    # ── 몸 벡터 ──
    def center_vec(self):
        """학습 데이터 전체 평균 몸 벡터 (258차원, 정규화 후 정확히 z=0, ~233Hz)."""
        if self.v is not None:
            return self.v.bnorm[0].detach().cpu().numpy().astype(np.float32)
        if self._center is None:
            import torch
            from soma_flow.synthesis.checkpoints import base as _base
            cands = [_base(), os.path.join(CK, 'base_v8.pt'), os.path.join(CK, 'base_for_flow.pt')]
            for cp in cands:
                if cp and os.path.exists(cp):
                    s = torch.load(cp, map_location='cpu', weights_only=False)
                    if 'bnorm' in s:
                        b0 = s['bnorm'][0]
                        self._center = (b0.detach().cpu().numpy() if hasattr(b0, 'detach') else np.asarray(b0)).astype(np.float32)
                        break
            if self._center is None:
                self._center = self.base_vec()
        return self._center.copy()

    def base_vec(self):
        if self._base is None:
            if os.path.exists(BASE_NPY):
                self._base = np.load(BASE_NPY).astype(np.float32)
            else:
                from soma_flow.synthesis.infer import soma_body_raw
                self._base = soma_body_raw()
        return self._base

    def speakers(self):
        if self._spk is None:
            self._spk = {k: np.array(v, np.float32) for k, v in json.load(open(BODY_VECTORS)).items()} if os.path.exists(BODY_VECTORS) else {}
        out = []
        for k, v in self._spk.items():
            out.append(dict(id=k, f0=round(float(np.exp(v[-2])), 1), sd=round(float(v[-1]), 3)))
        return out

    def body_vec(self, b):
        """b: {mode: center|soma|custom|speaker|raw|phys|artic, ...} → 258차원 원시 몸 벡터, 설명.
        기본값: mode='center'(학습 데이터 평균 몸 벡터, 정규화 후 z=0)."""
        from soma_flow.synthesis.infer import soma_body_raw
        from soma_flow.data.nonverbal import warp_mel
        mode = (b or {}).get('mode', 'center')
        if mode in ('center', 'mean'):
            v = self.center_vec()
            return v, dict(mode='center', f0=round(float(np.exp(v[256])), 1), sd=round(float(v[257]), 3))
        if mode == 'raw':                      # 실제 258차원 원값을 그대로
            v = np.asarray(b.get('vec') or [], np.float32)
            if v.shape != (258,):
                raise ValueError(f'몸 벡터 원값은 258개여야 합니다(받은 {v.size}개)')
            return v, dict(mode='raw', f0=round(float(np.exp(v[256])), 1), sd=round(float(v[257]), 3))
        if mode == 'sing_preset':              # 노래 커버 프리셋(center · soma 등)의 실제 258차원 값
            from soma_flow.synthesis.cover import cute_body
            from soma_flow.synthesis.cover_job import VOICES
            vkey = str(b.get('voice') or 'center')
            if vkey == 'center':
                v = self.center_vec()
                return v, dict(mode='sing_preset', voice='center', f0=round(float(np.exp(v[256])), 1), sd=round(float(v[257]), 3))
            vp = VOICES.get(vkey, VOICES['center'])
            v = np.asarray(cute_body(soma_body_raw(), vp[0], vp[1]), np.float32)
            return v, dict(mode='sing_preset', voice=vp[2], f0=round(float(np.exp(v[256])), 1), sd=round(float(v[257]), 3))
        if mode == 'phys':                     # 발성 기관 탭 설정 → 물리 합성 → 몸 벡터 변화량을 기준(기본 평균)에 더함
            return self.phys_body(b.get('cfg') or {}, float(b.get('strength', 1.0)), str(b.get('text') or ''),
                                  baseline=str(b.get('baseline') or 'center'))
        if mode == 'artic':                    # V8: 기본 baseline='center'(평균 몸 + 0σ), 'soma' 지정 시 소마 몸 + 소마 앵커
            baseline = str(b.get('baseline') or 'center')
            if b.get('const') is not None:
                c = np.asarray(b['const'], np.float32)
            elif baseline == 'soma':
                from soma_flow.articulatory.physics_bridge import soma_anchor
                anc = soma_anchor()
                c = (np.zeros(5, np.float32) if anc is None else anc) + np.asarray(b.get('delta') or [0] * 5, np.float32)
            else:
                c = np.asarray(b.get('delta') or [0] * 5, np.float32)
            if c.shape != (5,):
                raise ValueError('발성 기관 상수는 5개(성도 길이·H1-H2·기울기·숨 섞임·비강)여야 합니다')
            c = np.clip(c, -4, 4)
            bv = soma_body_raw() if baseline == 'soma' else self.center_vec()
            return bv, dict(mode='artic', baseline=baseline, f0=round(float(np.exp(bv[256])), 1), sd=round(float(bv[257]), 3),
                            artic_const=[round(float(x), 4) for x in c])
        if mode == 'soma':
            v = soma_body_raw()
            return v, dict(mode='soma', f0=round(float(np.exp(v[256])), 1), sd=round(float(v[257]), 3))
        if mode == 'speaker' and b.get('speaker'):
            self.speakers()
            src = self._spk.get(b['speaker'])
            if src is None:
                raise ValueError(f"학습 화자 {b['speaker']} 의 몸 벡터가 없습니다")
            mix = float(b.get('mix', 1.0))
            src = self.center_vec() * (1 - mix) + src * mix
        else:
            src = self.center_vec()
        k = float(b.get('k', 1.0))
        mm = warp_mel(np.stack([src[:128], src[128:256]]).astype(np.float64), k) if abs(k - 1.0) > 1e-6 else np.stack([src[:128], src[128:256]])
        f0 = float(b.get('f0', float(np.exp(src[-2]))))
        sd = float(b.get('sd', float(src[-1])))
        vec = np.concatenate([mm[0], mm[1], [np.log(max(f0, 40.0)), max(sd, .01)]]).astype(np.float32)
        return vec, dict(mode=mode, k=k, f0=f0, sd=sd, speaker=b.get('speaker'))

    PHYS_TEXT = '아 에 이 오 우 어 으. 안녕하세요, 오늘 노래 불러 볼게요.'

    def _phys_vec(self, cfg, text):
        """물리 발성 기관 합성 → 유성 프레임 멜 통계 + log f0 (학습 몸 벡터와 같은 계산)"""
        import pyworld as pw
        import torch
        from soma_flow.physics import engine as P
        from soma_flow.models.vocoder import mel as to_mel
        y, *_ = P.render(cfg, dict(mode='speak', text=text or self.PHYS_TEXT, seed=1, analyze=False))
        x = y.astype(np.float64)
        f0, t = pw.harvest(x, 44100, f0_floor=60, f0_ceil=1100, frame_period=512 / 44100 * 1000)
        with torch.inference_mode():
            m = to_mel(torch.from_numpy(y)[None])[0].T.cpu().numpy()
        n = min(len(m), len(f0)); v = f0[:n] > 50
        if v.sum() < 20:
            raise ValueError('발성 기관 설정에서 유성음이 거의 안 나옵니다(성대 진동·폐 압력 확인)')
        mm = m[:n][v]; lf = np.log(f0[:n][v])
        return np.concatenate([mm.mean(0), mm.std(0), [lf.mean(), lf.std()]]).astype(np.float32)

    def phys_body(self, cfg, strength=1.0, text='', baseline='center'):
        """기준 몸 벡터 + strength × (지금 기관 설정의 몸 벡터 − 기준 기관 설정의 몸 벡터).
        baseline='center'(기본): 학습 평균 몸(bnorm[0]) + 평균 물리 기본값(14.3cm·233Hz) + 상수 0σ 기준.
        baseline='soma'        : 소마 몸 + 소마 물리 기본값(11.5cm·300Hz) + 소마 앵커 기준."""
        from soma_flow.synthesis.infer import soma_body_raw
        base_key = 'soma' if baseline == 'soma' else 'center'
        key = (text or self.PHYS_TEXT, base_key)
        if getattr(self, '_phys_ref', None) is None or self._phys_ref[0] != key:
            ref_cfg = {'base': 'soma'} if base_key == 'soma' else {'base': 'default'}
            self._phys_ref = (key, self._phys_vec(ref_cfg, text))
        cur = self._phys_vec(cfg, text)
        ac, acinfo = None, {}
        try:                                    # 보정된 발성 기관 상수(기본 0σ + 차분, vtl·비강·긴장은 물리 값 기반) → V8 입구
            from soma_flow.articulatory.physics_bridge import phys_const
            c, acinfo = phys_const(cfg, strength, text or self.PHYS_TEXT, baseline=base_key)
            ac = None if c is None else [round(float(x), 4) for x in c]
        except Exception as e:
            acinfo = dict(error=str(e))
        d = cur - self._phys_ref[1]
        base_b = soma_body_raw().astype(np.float32) if base_key == 'soma' else self.center_vec()
        v = base_b + strength * d
        v[257] = max(float(v[257]), .01)
        return v, dict(mode='phys', baseline=base_key, strength=strength, f0=round(float(np.exp(v[256])), 1), sd=round(float(v[257]), 3),
                       delta_timbre=round(float(np.abs(d[:256]).mean()), 4), delta_f0_st=round(float(12 * d[256] / np.log(2)), 2),
                       artic_const=ac, artic_info=acinfo, artic_names=['성도 길이', 'H1-H2(성대 열림)', '음원 기울기', '숨 섞임', '비강'])

    # ── 합성 ──
    def _timbre_ref(self, o):
        if self._tref is None:
            from soma_flow.synthesis.infer import TIMBRE_REF_LINES
            acc = []
            import torch
            for i, t in enumerate(TIMBRE_REF_LINES[:6]):
                torch.manual_seed(1000 + i)
                self._one(t, dict(o, timbre_lock=0, sharpen=True, clean=True, emotion='neutral', intensity=1, style='anime',
                                  dur_temp=.6, pitch_temp=.8, pitch_range=1.6, body=dict(mode='center')), collect=acc)
            self._tref = torch.cat(acc, 1).mean(1).float().cpu().numpy()
        return self._tref

    def _one(self, text, o, collect=None):
        """한 문장 합성 → (파형, 모델이 그린 음높이 곡선 Hz(프레임 512/44100s), 정보)"""
        import torch
        from soma_flow.synthesis.infer import _cond_tensors, timbre_anchor
        from soma_flow.models.flow_mel import FlowPair, base_infer2, clean_silence
        from soma_flow.models.vocoder import vocode
        v = self.v
        M, mnorm, bnorm, dev = v.M, v.mnorm, v.bnorm, v.dev
        mdev = next(M.parameters()).device
        braw, binfo = self.body_vec(o.get('body'))
        if hasattr(M, 'artic'):                 # V8 이상: 발성 기관 값을 모델 입구에 직접
            M._artic_const = binfo.get('artic_const')
        clamp = float(o.get('clamp', 2.5))
        bz = (torch.as_tensor(braw, device=mdev, dtype=torch.float32) - bnorm[0].to(mdev)) / bnorm[1].to(mdev)
        clipped = int((bz.abs() > clamp).sum().item())
        b = bz.clamp(-clamp, clamp)[None]
        if hasattr(v, 'set_context'):
            v.set_context(text)
        if getattr(v, 'nv_tokens', False) and o.get('nv_auto', True):
            from soma_flow.text.korean import nv_auto
            text = nv_auto(text)
        emo = o.get('emotion', 'neutral')
        ids, pos, e, it, st, stch = _cond_tensors(text, emo, int(o.get('intensity', 1)), o.get('style', 'anime'), mdev)
        speed = float(o.get('speed', 1.0)); p_shift = float(o.get('pitch', 0.)); p_scale = float(o.get('expressive', 1.))
        e_shift = float(o.get('energy', 0.)); nfe = int(o.get('nfe', 16)); temp = float(o.get('temp', .667))
        f0v = None
        with torch.inference_mode():
            if v.flow is None:
                y, _ = M.infer(ids, pos, b, e, it, st, speed, p_shift, p_scale, e_shift)
                voiced = None
            elif isinstance(v.flow, FlowPair):
                mu, h, g, pad, kind, inp = base_infer2(M, ids, pos, b, e, it, st, speed, p_shift, p_scale, e_shift,
                                                       dur_flow=v.dur_flow if o.get('dur_flow', True) else None,
                                                       stretch=stch if o.get('stretch', True) else None,
                                                       dur_temp=float(o.get('dur_temp', .6)))
                reg = o.get('register_on', False)
                y, f0v = v.flow.sample(mu, h, g, pad, kind, inp, nfe, temp, pitch_temp=float(o.get('pitch_temp', .8)),
                                       pitch_range=float(o.get('pitch_range', 1.6)),
                                       register_hz=float(o.get('register_hz', 233.)) if reg else None,
                                       register_keep=float(o.get('register_keep', .2)),
                                       register_max_st=float(o.get('register_max_st', 2.)))
                voiced = (f0v[0] > 1).cpu().numpy()
                if o.get('sharpen', True):
                    from soma_flow.data.lab_sharp import sharpen as _sh
                    gain = [float(x) for x in (o.get('sharpen_gain') or [1.0, 1.0, 1.37, 1.5])][:4]
                    mm = (y[0].float() * mnorm[1].to(mdev) + mnorm[0].to(mdev)).T
                    mm = _sh(mm, voiced, gain)
                    y = ((mm.T - mnorm[0].to(mdev)) / mnorm[1].to(mdev))[None]
            else:
                from soma_flow.models.flow import base_infer
                mu, h, g, pad = base_infer(M, ids, pos, b, e, it, st, speed, p_shift, p_scale, e_shift)
                y = v.flow.sample(mu, h, g, pad, nfe, temp)
                voiced = None
            m = (y[0].float() * mnorm[1].to(mdev) + mnorm[0].to(mdev)).T
            if collect is not None and voiced is not None:
                collect.append(m[:, torch.as_tensor(voiced[:m.shape[1]], device=m.device)].detach())
                return None, None, None
            tl = float(o.get('timbre_lock', 0))
            if tl > 0 and voiced is not None:
                m = timbre_anchor(m, voiced, self._timbre_ref(o), tl)
            w = vocode(m, dev)
        if o.get('clean', True):
            w = clean_silence(w, thr_db=float(o.get('clean_db', -42.0)))
        w = (w / max(1e-4, float(np.abs(w).max())) * .9).astype(np.float32)
        info = dict(body=binfo, body_clipped=clipped, frames=int(m.shape[1]))
        return w, (f0v[0].float().cpu().numpy() if f0v is not None else None), info

    def _seed(self, o):
        import torch
        s = int(o.get('seed', -1))
        if s < 0:
            s = random.randrange(1 << 30)
        torch.manual_seed(s); random.seed(s); np.random.seed(s % (2 ** 32))
        return s

    def render(self, o, judge=None):
        if self.v is None:
            raise RuntimeError('신경망 목소리 모델을 먼저 불러와 주세요')
        text = str(o.get('text') or '').strip()
        if not text:
            raise ValueError('문장을 입력해 주세요')
        with self.lock:
            t = time.time()
            seed = self._seed(o)
            best_of = int(o.get('best_of', 1))
            pick = None
            from soma_flow.text.korean import split_long
            pieces = split_long(text, int(o.get('split_chars', 32))) if o.get('split', True) else [(text, 0.)]
            if not pieces:
                pieces = [(text, 0.)]
            from soma_flow.models import flow_mel as _F2
            from soma_flow.text.korean import ID as _ID
            ws, fs, durs, picks, info = [], [], [], [], None
            for k, (piece, pause) in enumerate(pieces):
                if o.get('nonverbal'):
                    w, f0v, inf, pk = self._nonverbal(piece, o, best_of, judge)
                elif best_of > 1 and judge is not None:
                    w, f0v, inf, pk = self._best(piece, o, best_of, judge)
                else:
                    (w, f0v, inf), pk = self._one(piece, o), None
                info = info or inf; picks.append(pk)
                n_gap = int(pause * 44100) if k < len(pieces) - 1 else 0
                ws += [w, np.zeros(n_gap, np.float32)]
                hop = 512
                f_len = int(np.ceil(len(w) / hop))
                fv = np.zeros(f_len, np.float32) if f0v is None else np.pad(np.asarray(f0v, np.float32)[:f_len], (0, max(0, f_len - len(f0v))))
                fs += [fv, np.zeros(n_gap // hop, np.float32)]
                if _F2.LAST_DUR is not None:                          # 몸 움직임: 조각별 음소 길이를 이어 붙인다
                    ids_, d_ = _F2.LAST_DUR
                    tot = int(d_.sum()); extra = max(0, f_len - tot) + n_gap // hop
                    durs.append((np.append(ids_, _ID['_']), np.append(d_, extra)))
                    _F2.LAST_DUR = None
            w = np.concatenate(ws).astype(np.float32)
            w = (w / max(1e-4, float(np.abs(w).max())) * .9).astype(np.float32)
            f0v = np.concatenate(fs) if any(x is not None for x in fs) else None
            if durs:
                _F2.LAST_DUR = (np.concatenate([a for a, _ in durs]), np.concatenate([b for _, b in durs]))
            pick = picks[0] if len(picks) == 1 else (dict(pieces=len(pieces), picks=picks) if any(picks) else None)
            info['pieces'] = len(pieces)
            info.update(seed=seed, elapsed=round(time.time() - t, 2), gen=self.gen, step=self.info.get('step'), pick=pick)
            from soma_flow.text.korean import spoken
            info['spoken'] = spoken(text)[0]
            return w, f0v, info

    def _best(self, text, o, n, judge):
        from soma_flow.text.korean import spoken
        from soma_flow.evaluation.judge import _cer
        laugh = re.compile(r'(?:[하흐헤호히크키킥][하흐헤호히크키킥]+)')
        same = lambda x: x.replace('의', '에')
        ref = same(laugh.sub('', spoken(text)[0]))
        target = float(o.get('target_cer', 0.0))
        best, tries = None, []
        for k in range(n):
            import torch
            torch.manual_seed(random.randrange(1 << 30))
            w, f0v, info = self._one(text, o)
            r = judge([w], [ref])
            hyp = same(laugh.sub('', r['heard'][0]))
            cer = _cer(ref, hyp)
            tries.append(dict(cer=round(cer, 3), mos=round(r['mos'][0], 2), heard=r['heard'][0]))
            if best is None or (cer, -r['mos'][0]) < (best[0], -best[1]):
                best = (cer, r['mos'][0], w, f0v, info)
            if cer <= target:
                break
        return best[2], best[3], best[4], dict(tries=tries, cer=round(best[0], 3), mos=round(best[1], 2))

    def _nonverbal(self, text, o, best_of, judge):
        """웃음(ㅋㅋ·하하)·숨소리 넣기: soma_flow.data.nonverbal.Talker 를 이 설정으로 돌린다"""
        import soma_flow.data.nonverbal as NV
        owner = self

        class _Adapter:
            dev = self.v.dev
            last_pick = None
            # 비언어 기호를 배운 세대(v6b~)는 웃음을 문장 안에서 직접 낸다. 그 전 세대는 웃음 모음집을 붙인다(laugh_inline 로 강제 가능)
            nv_tokens = bool(getattr(self.v, 'nv_tokens', False))
            laugh_token = bool(o.get('laugh_inline', nv_tokens))

            def synth(self_, t, emotion='neutral', intensity=1, **kw):
                w, _, _ = owner._one(t, dict(o, emotion=emotion, intensity=intensity))
                return w

            def synth_best(self_, t, n=4, emotion='neutral', intensity=1, **kw):
                if judge is None:
                    return self_.synth(t, emotion, intensity)
                w, _, _, pick = owner._best(t, dict(o, emotion=emotion, intensity=intensity), n, judge)
                self_.last_pick = pick
                return w

        if self._talker is None:
            self._talker = NV.Talker(voice=_Adapter(), laugh_mode=o.get('laugh_mode', 'soma'))
        else:
            self._talker.v = _Adapter()
            self._talker.laugh_mode = o.get('laugh_mode', 'soma')
        NV.BREATH_GAIN = float(o.get('breath_gain', 1.0))
        room = o.get('room_db', -60.0)
        room = None if room is None or float(room) <= -100 else float(room)
        w = self._talker.say(text, emotion=o.get('emotion', 'neutral'), intensity=int(o.get('intensity', 1)),
                             best_of=best_of if judge is not None else 1, breath=bool(o.get('breath', True)), room_db=room)
        info = dict(body=self.body_vec(o.get('body'))[1], nonverbal=True, laughs=len(self._talker.laughs), breaths=len(self._talker.breaths))
        return w.astype(np.float32), None, info, self._talker.v.last_pick
