"""움직임(동작 악보 → 조음 기관 동역학 → 성도 모양) + 억양(한국어 운율).

조음 음운론(articulatory phonology)의 방식:
  각 음절은 '동작(gesture)'들을 악보에 올린다 — 입술 닫기, 혀끝 붙이기, 혀몸 위치, 턱, 연구개 열기, 성문 벌리기.
  조음 기관 변수(tract variable)는 임계 감쇠 2차 시스템으로 '지금 활성화된 동작들의 목표'를 가중 평균해 따라간다.
  자음과 모음 동작이 같은 순간에 시작하고(CV 동시 시작) 시간적으로 겹치므로 동시조음이 저절로 생긴다.
학습되는 것: 모음별 혀·턱·입술 목표, 자음별 폐쇄 시간·협착 정도·위치·성문 동작 크기/타이밍·긴장, 운율과 음색 전반."""
import json
import os
from soma_flow.paths import CKPT_DIR
import math
import os

import numpy as np

from soma_flow.physics import korean_phones as korean
from soma_flow.physics.vocal_tract import FS, HOP, n_segments

FR = FS / HOP                       # 제어 프레임/초

# ── 학습되는 파라미터 (이름 → 기본값, 하한, 상한) ─────────────────
VOWELS = ['a', 'eo', 'o', 'u', 'eu', 'i', 'e']
VHANGUL = {'a': 'ㅏ', 'eo': 'ㅓ', 'o': 'ㅗ', 'u': 'ㅜ', 'eu': 'ㅡ', 'i': 'ㅣ', 'e': 'ㅔ'}
# 혀몸 위치(0 인두 ~ 1 경구개) · 혀몸 높이(0 높음/좁음 ~ 1 낮음) · 턱 · 입술 열림 · 입술 둥글기
_V0 = {'a': (.10, .55, .95, .95, .15), 'eo': (.18, .38, .6, .7, .3), 'o': (.45, .25, .45, .3, .85),
       'u': (.6, .15, .3, .2, .9), 'eu': (.66, .2, .35, .55, .15), 'i': (.95, .07, .3, .55, .05),
       'e': (.85, .3, .55, .7, .1)}
CKEYS = ['lip', 'lip+', 'lip*', 'lipN', 'tip', 'tip+', 'tip*', 'tipN', 'back', 'back+', 'back*',
         'fric', 'fric+', 'aff', 'aff+', 'aff*', 'h', 'r', 'l']
CNAME = {'lip': 'ㅂ', 'lip+': 'ㅃ', 'lip*': 'ㅍ', 'lipN': 'ㅁ', 'tip': 'ㄷ', 'tip+': 'ㄸ', 'tip*': 'ㅌ', 'tipN': 'ㄴ',
         'back': 'ㄱ', 'back+': 'ㄲ', 'back*': 'ㅋ', 'fric': 'ㅅ', 'fric+': 'ㅆ', 'aff': 'ㅈ', 'aff+': 'ㅉ', 'aff*': 'ㅊ',
         'h': 'ㅎ', 'r': 'ㄹ(탄설)', 'l': 'ㄹㄹ(설측)'}
ONSET = {'ㄱ': 'back', 'ㄲ': 'back+', 'ㅋ': 'back*', 'ㄴ': 'tipN', 'ㄷ': 'tip', 'ㄸ': 'tip+', 'ㅌ': 'tip*', 'ㄹ': 'r',
         'ㅁ': 'lipN', 'ㅂ': 'lip', 'ㅃ': 'lip+', 'ㅍ': 'lip*', 'ㅅ': 'fric', 'ㅆ': 'fric+', 'ㅈ': 'aff', 'ㅉ': 'aff+',
         'ㅊ': 'aff*', 'ㅎ': 'h'}
CODA = {'ㄱ': 'back', 'ㄴ': 'tipN', 'ㄷ': 'tip', 'ㄹ': 'rC', 'ㅁ': 'lipN', 'ㅂ': 'lip', 'ㅇ': 'backN'}


def _cdef(k):
    ten, asp, nas = '+' in k, '*' in k, 'N' in k
    b = k.rstrip('+*N')
    if nas:
        return dict(clo=.065, deg=0., loc=0., glo=.02, glt=0., tns=0., vel=1.)
    if b in ('lip', 'tip', 'back'):
        return dict(clo=.085 if ten else .068 if asp else .058, deg=0., loc=0., glo=.06 if ten else .78 if asp else .38,
                    glt=.0 if ten else .025 if asp else .005, tns=.75 if ten else .15 if asp else 0., vel=0.)
    if b == 'fric':
        return dict(clo=.13 if ten else .105, deg=.1 if ten else .12, loc=0., glo=.3 if ten else .62, glt=0., tns=.6 if ten else 0., vel=0.)
    if b == 'aff':
        return dict(clo=.1 if ten else .088, deg=.12, loc=0., glo=.06 if ten else .8 if asp else .4,
                    glt=.0 if ten else .03 if asp else .01, tns=.75 if ten else .15 if asp else 0., vel=0.)
    if b == 'h':
        return dict(clo=.075, deg=0., loc=0., glo=.72, glt=0., tns=0., vel=0.)
    if b == 'r':
        return dict(clo=.022, deg=.14, loc=0., glo=0., glt=0., tns=0., vel=0.)
    return dict(clo=.06, deg=.32, loc=0., glo=0., glt=0., tns=0., vel=0.)   # l


CB = dict(clo=(.012, .17), deg=(.0, .45), loc=(-3., 3.), glo=(0., 1.), glt=(-.03, .06), tns=(0., 1.), vel=(0., 1.))
GLOBAL = dict(   # 음색·발성·운율 전반
    g_asp=(1.0, .5, 2.), g_turb=(1.0, .5, 2.), g_vib=(.14, .05, .3), g_breath=(.18, 0., .8), g_jit=(.006, .002, .012),
    g_shim=(.05, .02, .09), g_int=(.3, 0., .6), tempo=(1.0, .8, 1.25), prange=(1.0, .75, 1.3), apH=(1.2, 1.0, 1.45),
    fall=(.75, .5, 1.0), qrise=(1.4, 1.1, 1.8), micro=(.1, 0., .25), stiff=(1.0, .7, 1.4), ps=(.85, .5, 1.0),
    tense=(.45, .1, .9), lead=(.02, 0., .08), vib=(.02, 0., .05))


def default_params():
    p = {}
    for v in VOWELS:
        for j, nm in enumerate(('tbcl', 'tbcd', 'jaw', 'la', 'lp')):
            p[f'v.{v}.{nm}'] = _V0[v][j]
    for k in CKEYS:
        for nm, val in _cdef(k).items():
            p[f'c.{k}.{nm}'] = val
    for k, (d, lo, hi) in GLOBAL.items():
        p[f'g.{k}'] = d
    return p


def bounds(name):
    """사람이 실제로 쓰는 범위만 허용한다(학습이 귀를 속이는 극단적 근육 사용을 막는다)."""
    if name.startswith('v.'):
        _, v, nm = name.split('.')
        d = _V0[v][('tbcl', 'tbcd', 'jaw', 'la', 'lp').index(nm)]
        return max(0.0, d - .25), min(1.0, d + .25)
    if name.startswith('c.'):
        _, k, nm = name.split('.')
        lo, hi = CB[nm]
        d = _cdef(k)[nm]
        if nm == 'glo':                       # 성문: 된소리는 닫힘, 예사소리는 중간, 거센소리·마찰은 크게
            lo, hi = (0., .2) if '+' in k else (.5, 1.) if ('*' in k or k in ('fric', 'h')) else (0., .6) if 'N' not in k else (0., .15)
        if nm == 'deg' and d == 0:            # 완전 폐쇄 자음은 폐쇄 유지
            hi = .05
        if nm == 'vel':
            lo, hi = (.6, 1.) if 'N' in k else (0., .1)
        if nm == 'clo':
            lo, hi = max(lo, d * .55), min(hi, d * 1.6)
        return lo, hi
    return GLOBAL[name[2:]][1:]


def clip(p):
    return {k: float(min(max(v, bounds(k)[0]), bounds(k)[1])) for k, v in p.items()}


# ── 몸(기본값: 학습 데이터 평균 성도 14.3cm · 기본 음높이 233Hz) ───────────────
BODY = dict(tract_cm=14.3, f0=233.0)
BODY_SOMA = dict(tract_cm=11.5, f0=300.0)   # 예전 기준 프리셋 보존


# ── 조음 기관 변수 ────────────────────────────────────────────
TV = ['TBCL', 'TBCD', 'JAW', 'LA', 'LP', 'TTCL', 'TTCD', 'VEL', 'GLO', 'TNS']
# 고유 시정수(초). 입술·혀끝은 빠르고 혀몸·턱은 느리다(사람의 조음 속도 순서).
TAU = dict(TBCL=.035, TBCD=.022, JAW=.05, LA=.018, LP=.04, TTCL=.02, TTCD=.014, VEL=.035, GLO=.02, TNS=.06)
NEUTRAL = dict(TBCL=22., TBCD=1.3, JAW=1.0, LA=1.0, LP=.3, TTCL=38., TTCD=3.0, VEL=0., GLO=.06, TNS=.45)


def vowel_tv(p, v):
    g = lambda nm: p[f'v.{v}.{nm}']
    return dict(TBCL=12 + g('tbcl') * 22, TBCD=.15 + g('tbcd') * 1.8, JAW=.7 + g('jaw') * .7,
                LA=.1 + g('la') * 1.7, LP=g('lp'))


class Score:
    def __init__(self):
        self.g = []       # (tv, target, t0, t1, weight)

    def add(self, tv, target, t0, t1, w=1.0):
        if t1 > t0:
            self.g.append((tv, float(target), float(t0), float(t1), float(w)))


def _ramp(t, t0, t1, r=.012):
    return np.clip(np.minimum((t - t0) / r + .5, (t1 - t) / r + .5), 0, 1)


def tract_motion(score, F, stiff):
    """동작 악보 → 조음 기관 변수 궤적 (F, len(TV))"""
    t = np.arange(F) / FR
    num = {k: np.zeros(F) for k in TV}
    den = {k: np.zeros(F) for k in TV}
    for tv, tg, t0, t1, w in score.g:
        a = _ramp(t, t0, t1) * w
        num[tv] += a * tg
        den[tv] += a
    out = np.zeros((F, len(TV)))
    dt = 1.0 / FR
    for j, k in enumerate(TV):
        base_w = .08 if k not in ('GLO', 'TNS') else .3
        tgt = (num[k] + base_w * NEUTRAL[k]) / (den[k] + base_w)
        w0 = 1.0 / (TAU[k] / stiff)
        x, vx = tgt[0], 0.0
        col = out[:, j]
        for i in range(F):                       # 임계 감쇠 2차: x'' = w²(T-x) - 2w x'
            ax = w0 * w0 * (tgt[i] - x) - 2 * w0 * vx
            vx += ax * dt
            x += vx * dt
            col[i] = x
    return out


def area_function(tvs, n):
    """조음 기관 변수 → 성도 지름 (F, n)"""
    x = np.arange(n) * 44.0 / n
    TBCL, TBCD, JAW, LA, LP, TTCL, TTCD = (tvs[:, TV.index(k)][:, None] for k in ('TBCL', 'TBCD', 'JAW', 'LA', 'LP', 'TTCL', 'TTCD'))
    base = np.where(x < 4, .72, np.where(x < 9, 1.5, 1.85))[None, :]
    oral = (x > 26)[None, :]
    d = np.where(oral, base * JAW, base * (1 + (JAW - 1) * .35))
    g = np.exp(-((x[None, :] - TBCL) / 5.5) ** 2)
    d = d - (d - np.minimum(d, np.maximum(TBCD, 0))) * g
    g2 = np.exp(-((x[None, :] - TTCL) / 1.8) ** 2) * (TTCD < 2.9)
    d = d - (d - np.minimum(d, np.maximum(TTCD, 0))) * g2
    lip_start = 41 - np.clip(LP, 0, 1) * 4
    lipd = np.maximum(LA, 0) * (.75 + .25 * JAW)
    d = np.where(x[None, :] >= lip_start, np.minimum(d * .6 + lipd * .4, lipd + .25 * (x[None, :] < 42)), d)
    d = np.where(x[None, :] >= 41, np.minimum(d, np.maximum(LA, 0)), d)
    return np.maximum(d, 0.0)


# ── 운율 + 악보 만들기 ───────────────────────────────────────
STRONG = set('ㅋㅌㅍㅊㄲㄸㅃㅆㅉㅅㅎ')
PLACE_TT = {'tip': 38.0, 'fric': 39.5, 'aff': 37.5, 'r': 38.0, 'l': 38.0}


def _note_hz(n, key=0):
    import re
    m = re.match(r'^([A-G])([#b]?)(\d)(?::([\d.]+))?$', n)
    if not m:
        return None, 1.0
    midi = 12 * (int(m.group(3)) + 1) + {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}[m.group(1)] \
        + (1 if m.group(2) == '#' else -1 if m.group(2) == 'b' else 0) + key
    return 440 * 2 ** ((midi - 69) / 12), float(m.group(4) or 1)


def build(text, p, body=BODY, mode='speak', notes='', bpm=110, key=0, rng=None):
    """→ dict(controls…, syllables=[(글자, 시작, 끝)], pron)"""
    rng = rng or np.random.default_rng(0)
    pron, aps = korean.analyze(text)
    gp = lambda k: p['g.' + k]
    sc = Score()
    f0pts = []            # (t, hz)
    pspts = []            # (t, 압력)
    sylls = []
    t = .12
    B = body['f0'] * 1.0
    first = True
    ns = notes.split() if mode == 'sing' else []
    ni = 0
    allsyl = sum(len(a['syl']) for a in aps)
    si = 0
    pspts.append((0.0, 0.0))
    for ai, ap in enumerate(aps):
        m = len(ap['syl'])
        ip_end = bool(ap['pu']) or ai == len(aps) - 1
        q = ap['pu'] == '?'
        for i, s in enumerate(ap['syl']):
            ck = ONSET.get(s['onset'], '')
            if s['ll']:
                ck = 'l'
            C = {nm: p[f'c.{ck}.{nm}'] for nm in CB} if ck else None
            pre = C['clo'] if C else 0.0
            # 길이
            if mode == 'sing':
                while ni < len(ns) and ns[ni].startswith('R'):
                    t += float((ns[ni].split(':') + ['1'])[1]) * 60 / bpm; ni += 1; first = True
                hz, beats = _note_hz(ns[ni % max(1, len(ns))], key) if ns else (B, 1.0)
                ni += 1
                dur = beats * 60 / bpm
                f0a = f0b = hz or B
            else:
                dur = (.165 + (.04 if s['coda'] else 0) + pre * .35) / gp('tempo')
                if i == m - 1:
                    dur *= 1.6 if ip_end else 1.22
                lv = (gp('apH') * .97 if s['onset'] in STRONG else .9) if i == 0 else gp('apH') if i == 1 else \
                    .92 if i == m - 2 else gp('apH') * .96 if i == m - 1 else gp('apH') * .95
                if m == 1:
                    lv = gp('apH') if s['onset'] in STRONG else 1.02
                lv = 1 + (lv - 1) * gp('prange')
                decl = 1 - .13 * si / max(1, allsyl - 1)
                f0a = f0b = B * lv * decl
                if i == m - 1 and ip_end:
                    if q:
                        f0a, f0b = B * .95 * decl, B * gp('qrise')
                    else:
                        f0b = f0a * gp('fall')
            ts = t - min(pre, dur * .35)            # 자음은 박자 앞에서 시작
            g0 = ts - .1 if first else ts           # 말의 첫 자음은 소리 내기 전에 미리 자세를 잡는다
            tb = t
            te = t + dur
            sylls.append((s['ch'], ts, te))
            # 모음 동작(자음과 같은 순간 시작 = CV 동시 시작)
            vs = s['vowels']
            if len(vs) > 1:
                g1 = vowel_tv(p, vs[0]) if vs[0] in VOWELS else None
                if g1:
                    for k, val in g1.items():
                        sc.add(k, val, ts, tb + .055, 1.0)
            vt = vowel_tv(p, vs[-1])
            for k, val in vt.items():
                sc.add(k, val, ts if len(vs) == 1 else tb + .03, te + .03, .9)
            # 초성
            if C:
                b = ck.rstrip('+*N')
                tr = ts + C['clo']                  # 개방 시점
                if b == 'lip':
                    sc.add('LA', -.6 + C['deg'], g0, tr, 40)
                elif b in ('tip', 'r', 'l'):
                    sc.add('TTCL', PLACE_TT[b] + C['loc'], g0 - .02, tr + .01, 40)
                    sc.add('TTCD', C['deg'] if b != 'tip' else -.6 + C['deg'], g0, tr, 40)
                elif b == 'back':
                    sc.add('TBCL', 27 + C['loc'], g0 - .02, tr, 40)
                    sc.add('TBCD', -.6 + C['deg'], g0, tr, 40)
                elif b == 'fric':
                    sc.add('TTCL', PLACE_TT['fric'] + C['loc'], g0 - .02, tr + .01, 40)
                    sc.add('TTCD', C['deg'], g0, tr, 40)
                elif b == 'aff':
                    sc.add('TTCL', PLACE_TT['aff'] + C['loc'], g0 - .02, tr + .02, 40)
                    sc.add('TTCD', -.6, g0, ts + C['clo'] * .5, 40)
                    sc.add('TTCD', C['deg'], ts + C['clo'] * .5, tr, 40)
                if 'N' in ck:
                    sc.add('VEL', C['vel'], g0 - .07, tr + .02, 6)
                if C['glo'] > .03 and b != 'h':
                    c = tr + C['glt'] - (C['clo'] * .5 if b in ('fric',) else 0)
                    w = C['clo'] * .55 + (.06 if '*' in ck else .035)
                    sc.add('GLO', C['glo'], c - w - .03, c + w * .7, 8)
                if b == 'h':
                    sc.add('GLO', C['glo'], ts - .05, tr + .01, 8)
                if C['tns'] > 0:
                    sc.add('TNS', min(1, gp('tense') + C['tns']), ts, tb + .1, 4)
                # 미세 억양: 거센·된소리 뒤 모음은 높게, 예사소리는 낮게 시작
                bump = gp('micro') * (1.0 if ('*' in ck or '+' in ck or b in ('fric', 'h')) else -.6 if b in ('lip', 'tip', 'back', 'aff') else 0)
                f0pts.append((tb, f0a * (1 + bump)))
            else:
                f0pts.append((tb, f0a))
            f0pts.append((tb + dur * .5, (f0a + f0b) / 2))
            f0pts.append((te - .01, f0b))
            # 받침
            if s['coda']:
                ck2 = CODA[s['coda']]
                c0 = te - .085
                hold = .3 if (i == m - 1 and ip_end) else 0.0     # 말 끝 받침은 숨이 다 빠질 때까지 닫아 둔다
                if ck2.startswith('lip'):
                    sc.add('LA', -.6, c0, te + .01 + hold, 40)
                elif ck2.startswith('tip'):
                    sc.add('TTCL', 38, c0 - .02, te + .01 + hold, 40); sc.add('TTCD', -.6, c0, te + .01 + hold, 40)
                elif ck2.startswith('back'):
                    sc.add('TBCL', 27, c0 - .02, te + .01 + hold, 40); sc.add('TBCD', -.6, c0, te + .01 + hold, 40)
                elif ck2 == 'rC':
                    sc.add('TTCL', 38, c0 - .02, te + .01 + hold, 40); sc.add('TTCD', .3, c0, te + .01 + hold, 40)
                if ck2.endswith('N'):
                    sc.add('VEL', 1.0, c0 - .08, te + .02 + hold, 6)
            # 호흡 압력: 문장 시작에 차오르고, 끝에서 빠진다
            loud = gp('ps') * (1 - .12 * si / max(1, allsyl))
            if first:
                pspts.append((ts - .07, 0.0)); pspts.append((ts + .01, loud))
                breath_end = ts + (C['clo'] if (C and C['glo'] > .3) else -.07)
                sc.add('GLO', .5, max(0.0, ts - .3), breath_end, 5)
            pspts.append((te, loud * (.9 if (i == m - 1 and ip_end) else 1)))
            t = te
            first = False
            si += 1
        if ap['pu']:
            pspts.append((t + .05, 0.0))
            sc.add('GLO', .55, t + .02, t + (.25 if ap['pu'] == ',' else .4), 3)   # 쉬는 동안 숨 들이쉬기
            t += .25 if ap['pu'] == ',' else .4
            first = True
        else:
            t += .01
    total = t + .3
    pspts.append((t + .06, 0.0)); pspts.append((total, 0.0))
    F = int(total * FR) + 2
    tt = np.arange(F) / FR
    tvs = tract_motion(sc, F, gp('stiff'))
    n = n_segments(body['tract_cm'])
    diam = area_function(tvs, n)
    # 음높이: 목표점 사이를 잇고, 2차 시스템으로 부드럽게(사람의 성대 근육은 순간이동하지 않는다)
    f0pts.sort()
    ft = np.array([a for a, _ in f0pts]); fv = np.array([b for _, b in f0pts])
    f0t = np.interp(tt + gp('lead'), ft, fv) if len(ft) else np.full(F, B)
    f0 = np.empty(F); x, vx, w0, dt = f0t[0], 0.0, 1 / .035, 1 / FR
    for i in range(F):
        ax = w0 * w0 * (f0t[i] - x) - 2 * .8 * w0 * vx
        vx += ax * dt; x += vx * dt; f0[i] = x
    if mode == 'sing':
        vibr = gp('vib') * np.clip((tt - .25) * 3, 0, 1) * np.sin(2 * np.pi * 5.5 * tt)
        f0 *= 1 + vibr
    pt = np.array([a for a, _ in pspts]); pv = np.array([b for _, b in pspts])
    order = np.argsort(pt, kind='stable')
    ps = np.interp(tt, pt[order], pv[order])
    ps = np.convolve(ps, np.ones(9) / 9, mode='same')
    glo = np.clip(tvs[:, TV.index('GLO')], 0, 1)
    tense = np.clip(tvs[:, TV.index('TNS')] * 0 + gp('tense') + (tvs[:, TV.index('TNS')] - NEUTRAL['TNS']), 0, 1)
    vel = np.clip(tvs[:, TV.index('VEL')], 0, 1)
    return dict(diam=np.ascontiguousarray(diam), vel=vel, glo=glo, f0=f0, ps=ps, tense=tense, sylls=sylls, pron=pron,
                tvs=tvs, total=total)


def gains(p):
    return np.array([p['g.g_asp'], p['g.g_turb'], p['g.g_vib'], p['g.g_breath'], p['g.g_jit'], p['g.g_shim'], p['g.g_int'],
                     NOISE_K['asp'], NOISE_K['turb']])


NOISE_K = {'asp': 0.03, 'turb': 0.1}     # calibrate.py 가 사람 기준 크기비로 맞춘다


def render(text, p, body=BODY, mode='speak', notes='', bpm=110, key=0, seed=1):
    from soma_flow.physics.vocal_tract import synth
    c = build(text, p, body, mode, notes, bpm, key)
    y = synth(c['diam'], c['vel'], c['glo'], c['f0'], c['ps'], c['tense'], gains(p), seed)
    pk = float(np.max(np.abs(y))) + 1e-9
    return (y / pk * .9).astype(np.float32), c


PARAMS_PATH = os.path.join(CKPT_DIR, 'physics', 'soma_voice.json')


def load_params():
    p = default_params()
    try:
        with open(PARAMS_PATH, encoding='utf-8') as f:
            saved = json.load(f)
        p.update({k: v for k, v in saved.get('params', {}).items() if k in p})
        body = saved.get('body', BODY)
    except Exception:
        body = dict(BODY)
    return clip(p), body


def save_params(p, body, extra=None):
    tmp = PARAMS_PATH + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump({'params': p, 'body': body, **(extra or {})}, f, ensure_ascii=False, indent=1)
    os.replace(tmp, PARAMS_PATH)
