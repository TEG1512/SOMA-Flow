"""발성 기관 엔진(engine/) 테스트용 확장.

engine/vocal.py 의 synth 와 같은 물리(공기역학 + Kelly-Lochbaum 성도 + 비강)를 쓰되,
코드 안에 상수로 박혀 있던 '성대 모양'(열림 비율 · 비대칭 · 닫힘 급함 · 누설 …)과 '성도 음향'(반사 · 손실 · 방사 …)
값을 모두 바깥에서 바꿀 수 있게 한 복사본이다. 기본값을 그대로 쓰면 원래 엔진과 같은 소리가 난다.
원래 engine/ 파일은 건드리지 않는다(학습 코드가 그대로 쓰고 있으므로)."""
import math

import numpy as np
from numba import njit

from soma_flow.physics import gestures as G
from soma_flow.physics.vocal_tract import FS, HOP, SEG_CM, n_segments

# ── 성대 모양 · 성도 음향 파라미터 (이름, 기본값, 하한, 상한, 그룹, 이름표, 설명) ──────────────
SHAPE = [
    # 성대 모양(한 주기 안의 넓이 파형)
    ('oq0', .75, .30, .98, 'glottis', '열림 구간 비율 (OQ)', '한 주기 중 성대가 열려 있는 비율. 클수록 부드럽고 숨 섞인 소리, 작을수록 단단한 소리'),
    ('oq_k', .25, -.30, .60, 'glottis', '긴장 → 열림 감소', '성대 긴장이 높아질 때 열림 구간이 얼마나 줄어드는가'),
    ('sk0', .62, .20, .90, 'glottis', '열림 비대칭 (SQ)', '열림 구간 중 열리는 데 쓰는 비율. 클수록 천천히 열리고 빨리 닫힘'),
    ('sk_k', .12, -.30, .30, 'glottis', '긴장 → 비대칭 변화', '긴장에 따라 열림 비대칭이 얼마나 커지는가'),
    ('cp0', 1.0, .30, 4.0, 'glottis', '닫힘 급함 (기본)', '닫히는 곡선의 지수. 클수록 갑자기 닫혀 고음 배음이 밝아짐'),
    ('cp_k', 1.5, 0.0, 4.0, 'glottis', '긴장 → 닫힘 급함', '긴장할수록 닫힘이 얼마나 더 급해지는가'),
    ('leak', .012, 0.0, .15, 'glottis', '성문 상시 틈 (누설)', '닫혀 있어도 남는 틈. 클수록 숨소리 섞인(breathy) 음색'),
    ('abd', .45, .10, 1.0, 'glottis', '성문 벌림 → 넓이', '성문 벌림 명령이 실제 넓이로 바뀌는 배율'),
    ('vthr', .32, .10, .80, 'glottis', '진동 멈춤 시작 벌림', '성문이 이만큼 벌어지면 성대 진동이 줄어들기 시작'),
    ('vspan', .30, .05, .80, 'glottis', '진동 멈춤 폭', '진동이 완전히 멈출 때까지의 벌림 폭'),
    ('dc_base', .015, 0.0, .10, 'glottis', '직류 흐름 기본 넓이', '공기역학 계산에 쓰는 평균 성문 넓이(기본)'),
    ('dc_vib', .06, 0.0, .20, 'glottis', '진동 중 평균 넓이', '진동하는 동안 더해지는 평균 넓이'),
    ('inert', .30, .02, 1.0, 'glottis', '성문 공기 관성', '작을수록 흐름 파형이 기울고 부드러워짐(1 = 관성 없음)'),
    ('drift', .03, 0.0, .15, 'glottis', '음높이 느린 흔들림', '사람 성대처럼 음높이가 아주 천천히 떠도는 정도'),
    ('po_rate', .0045, .0005, .02, 'glottis', '입안 압력 반응 속도', '입을 막았을 때 입안 압력이 차오르는 속도'),
    # 성도 · 비강 음향
    ('grefl', .78, 0.0, .99, 'tract', '성문 끝 반사', '성대 쪽 끝에서 음파가 되돌아오는 정도'),
    ('grefl_g', .60, 0.0, 1.0, 'tract', '벌림 → 성문 반사 감소', '성문이 벌어질수록 반사가 줄어드는 정도'),
    ('lrefl', .86, .30, .99, 'tract', '입술 끝 반사', '입술에서 되돌아오는 정도. 클수록 공명이 날카로움'),
    ('llp', .55, .05, 1.0, 'tract', '입술 방사 저역 통과', '작을수록 입술에서 고음이 덜 반사(둥근 소리)'),
    ('wall', .0016, 0.0, .010, 'tract', '성도 벽 손실', '좁은 관일수록 커지는 점성·벽 진동 손실. 클수록 공명이 둔해짐'),
    ('nrefl', .85, .30, .99, 'tract', '콧구멍 반사', '비강 끝에서의 반사'),
    ('nloss', .995, .950, 1.0, 'tract', '비강 손실', '1 에 가까울수록 손실이 적어 콧소리가 강함'),
    ('velmax', .55, .10, 1.20, 'tract', '연구개 최대 열림', '비음(ㅁ·ㄴ·ㅇ)에서 코로 가는 길이 열리는 크기'),
    ('outlp', .70, .10, 1.0, 'tract', '출력 밝기 (저역 통과)', '작을수록 고음이 깎여 어두운 소리'),
    ('tthr', .35, .05, 1.50, 'tract', '난류 임계 속도', '좁은 곳 공기 속도가 이 값을 넘으면 마찰 잡음이 생김'),
    ('tspan', 1.2, .20, 4.0, 'tract', '난류 증가 폭', '임계 이후 잡음이 최대가 될 때까지의 속도 폭'),
]
SHAPE_KEYS = [s[0] for s in SHAPE]
SHAPE_DEFAULT = {s[0]: s[1] for s in SHAPE}

# ── 엔진 바깥에서 제어 곡선에 더하는 실험 값 ─────────────────────
EXTRA = [
    ('nasal_add', 0.0, 0.0, 1.0, '전체 콧소리 추가', '모든 구간에서 연구개를 이만큼 더 연다(비성)'),
    ('glo_add', 0.0, -.20, .80, '성문 벌림 추가 (속삭임)', '크게 올리면 성대 진동이 멈춰 속삭이는 소리'),
    ('tense_add', 0.0, -.50, .50, '성대 긴장 추가', '전체 긴장 오프셋. +는 단단하고 밝게, -는 부드럽게'),
    ('ps_scale', 1.0, .30, 1.50, '폐 압력 배율', '성량·힘. 너무 낮으면 진동이 끊김'),
    ('f0_scale', 1.0, .50, 2.00, '음높이 배율', '만들어진 억양 곡선 전체를 곱한다(몸의 기본 음높이와 별도)'),
    ('trem_depth', 0.0, 0.0, .10, '떨림(트레몰로) 깊이', '음높이를 주기적으로 흔드는 정도(말·노래 모두)'),
    ('trem_rate', 5.5, 1.0, 12.0, '떨림 속도 (Hz)', '초당 떨림 횟수'),
]
EXTRA_DEFAULT = {e[0]: e[1] for e in EXTRA}

NOISE = [('asp', .03, 0.0, .20, '기식 잡음 기준 세기', 'ㅎ·거센소리·숨소리 잡음의 절대 크기(calibrate.py 보정값)'),
         ('turb', .10, 0.0, .50, '마찰 잡음 기준 세기', 'ㅅ·ㅆ·ㅈ 마찰 잡음의 절대 크기')]

BODY_RANGE = dict(tract_cm=(8.0, 20.0), f0=(60.0, 700.0))

GLOBAL_LABEL = {
    'g_asp': ('기식 잡음 배율', '성문 난류(숨·ㅎ)의 세기'), 'g_turb': ('마찰 잡음 배율', '좁은 곳 난류(ㅅ·ㅈ)의 세기'),
    'g_vib': ('성대 진동 크기', '한 주기 동안 성대가 열리는 최대 넓이. 크면 크고 단단한 소리'),
    'g_breath': ('숨 섞임', '성문 흐름에 섞이는 기식 잡음'), 'g_jit': ('지터 (주기 흔들림)', '주기마다 음높이가 미세하게 흔들림'),
    'g_shim': ('시머 (진폭 흔들림)', '주기마다 크기가 미세하게 흔들림'), 'g_int': ('성대-성도 상호작용', '성도 음압이 성문 흐름에 되먹임되는 정도'),
    'tempo': ('말 빠르기', '1보다 크면 빠르게'), 'prange': ('억양 폭', '강세구 높낮이 폭'),
    'apH': ('강세구 높은 음', '강세구 둘째 음절의 높이 배율'), 'fall': ('평서문 끝 내림', '문장 끝 음높이 비율(작을수록 크게 내림)'),
    'qrise': ('의문문 끝 올림', '물음표 문장 끝 음높이 배율'), 'micro': ('자음 미세 억양', '거센·된소리 뒤 높게, 예사소리 뒤 낮게'),
    'stiff': ('조음 근육 강성', '클수록 혀·입술이 빨리 움직임(또렷)'), 'ps': ('폐 압력 (성량)', '기본 호흡 압력'),
    'tense': ('성대 긴장 (기본)', '성대 모양(열림·비대칭·닫힘)에 연결되는 긴장값'),
    'lead': ('음높이 선행 시간', '억양이 조음보다 얼마나 먼저 움직이는가(초)'), 'vib': ('노래 비브라토', '노래할 때 음높이 흔들림 깊이'),
}
GLOBAL_GROUP = {'g_asp': 'voice', 'g_turb': 'voice', 'g_vib': 'voice', 'g_breath': 'voice', 'g_jit': 'voice', 'g_shim': 'voice',
                'g_int': 'voice', 'tense': 'voice', 'ps': 'voice'}
VOWEL_PARAM = [('tbcl', '혀몸 앞뒤 위치', '0 = 인두(뒤) ~ 1 = 경구개(앞)'), ('tbcd', '혀몸 높이 (틈)', '0 = 높고 좁음 ~ 1 = 낮고 넓음'),
               ('jaw', '턱 벌림', '클수록 입이 크게 벌어짐'), ('la', '입술 열림', '입술 틈 크기'), ('lp', '입술 둥글기', '입술을 앞으로 내밀어 둥글게')]
CONS_PARAM = [('clo', '폐쇄 시간 (초)', '막고 있는 시간'), ('deg', '협착 정도', '0 = 완전 폐쇄, 클수록 틈'),
              ('loc', '조음 위치 이동', '−면 뒤로, +면 앞으로(구간 단위)'), ('glo', '성문 벌림', '거센소리·마찰음은 크게, 된소리는 닫힘'),
              ('glt', '성문 동작 타이밍', '개방 시점 대비 성문 동작의 지연(초)'), ('tns', '긴장 (된소리)', '성대 긴장 추가'),
              ('vel', '연구개 열림', '비음일수록 큼')]

# 성인 남성(성도 17.5cm) 기준 한국어 모음 공명 근사 → 몸 크기 비율로 환산해 '목표'로 표시
VOWEL_REF = {'a': (740, 1250, 2600), 'eo': (580, 900, 2550), 'o': (400, 720, 2500), 'u': (330, 800, 2300),
             'eu': (350, 1400, 2400), 'i': (280, 2250, 3000), 'e': (450, 1950, 2600)}


# ── 확장 합성기 ─────────────────────────────────────────────
@njit(cache=True, fastmath=True, nogil=True)
def _xs(s):
    s ^= (s << np.uint64(13)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    s ^= s >> np.uint64(7)
    s ^= (s << np.uint64(17)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return s


@njit(cache=True, fastmath=True, nogil=True)
def synth_ex(diam, vel, glo, f0, ps, tense, gains, sh, seed):
    """soma_flow.physics.vocal_tract.synth 와 같은 물리 + sh(성대 모양·성도 음향 26개). 반환: (파형, 성문 흐름 U, 성문 넓이 Ag)"""
    F, n = diam.shape
    N = (F - 1) * HOP
    out = np.zeros(N, np.float32)
    ug = np.zeros(N, np.float32)
    ag = np.zeros(N, np.float32)
    nn = max(10, int(n * 28 / 44))
    v = int(n * 17 / 44)
    R = np.zeros(n); L = np.zeros(n); jR = np.zeros(n + 1); jL = np.zeros(n + 1)
    A = np.zeros(n); refl = np.zeros(n + 1); loss = np.zeros(n)
    nR = np.zeros(nn); nL = np.zeros(nn); njR = np.zeros(nn + 1); njL = np.zeros(nn + 1)
    nA = np.zeros(nn); nrefl = np.zeros(nn + 1)
    for i in range(nn):
        x = 2.0 * i / nn
        d = 0.4 + 1.6 * x if x < 1 else 0.5 + 1.5 * (2 - x)
        d = min(d, 1.9)
        nA[i] = d * d
    for i in range(1, nn):
        nrefl[i] = (nA[i - 1] - nA[i]) / (nA[i - 1] + nA[i])
    oq0, oqk, sk0, skk, cp0, cpk = sh[0], sh[1], sh[2], sh[3], sh[4], sh[5]
    leak, abd, vthr, vspan, dcb, dcv = sh[6], sh[7], sh[8], sh[9], sh[10], sh[11]
    inert, drift, porate = sh[12], sh[13], sh[14]
    grefl, greflg, lrefl, llp, wall, nref = sh[15], sh[16], sh[17], sh[18], sh[19], sh[20]
    nloss, velmax, outlp, tthr, tspan = sh[21], sh[22], sh[23], sh[24], sh[25]
    rs = np.uint64(seed * 2654435761 + 12345)
    g_asp, g_turb, g_vib, g_breath, g_jit, g_shim, g_int = gains[0], gains[1], gains[2], gains[3], gains[4], gains[5], gains[6]
    K_ASP, K_TURB = gains[7], gains[8]
    ph = 0.0; U = 0.0; Po = 0.0; jit = 1.0; shim = 1.0
    lipLP = 0.0; yprev = 0.0; lp1 = 0.0; lp2 = 0.0; hp = 0.0; hprev = 0.0
    tn1 = 0.0; tn2 = 0.0; gn1 = 0.0; gn2 = 0.0; gn3 = 0.0; tn3 = 0.0
    imin = n - 1; Amin = 1.0; rl = 0.0; rr = 0.0; rn = 0.0
    wan = 0.0; wan2 = 0.0
    for s in range(N):
        fr = s // HOP
        a = (s - fr * HOP) / HOP
        if s % 2 == 0:
            Amin = 1e9
            for i in range(n):
                d = diam[fr, i] * (1 - a) + diam[fr + 1, i] * a
                if d < 0.0:
                    d = 0.0
                A[i] = d * d + 3e-4
                if i > 2 and A[i] < Amin:
                    Amin = A[i]; imin = i
                loss[i] = 1.0 - wall / max(d, 0.12)
            for i in range(1, n):
                sm = A[i - 1] + A[i]
                refl[i] = (A[i - 1] - A[i]) / sm
            vd = vel[fr] * (1 - a) + vel[fr + 1] * a
            nA[0] = (0.01 + vd * velmax) ** 2
            nrefl[1] = (nA[0] - nA[1]) / (nA[0] + nA[1])
            aa = A[v - 1]; bb = A[v]; cc = nA[0]; sm = aa + bb + cc + 1e-9
            rl = (2 * aa - sm) / sm; rr = (2 * bb - sm) / sm; rn = (2 * cc - sm) / sm
        g = glo[fr] * (1 - a) + glo[fr + 1] * a
        P = ps[fr] * (1 - a) + ps[fr + 1] * a
        te = tense[fr] * (1 - a) + tense[fr + 1] * a
        ff = f0[fr] * (1 - a) + f0[fr + 1] * a
        rs = _xs(rs); nz1 = (rs >> np.uint64(11)) * (1.0 / 9007199254740992.0) * 2 - 1
        rs = _xs(rs); nz2 = (rs >> np.uint64(11)) * (1.0 / 9007199254740992.0) * 2 - 1
        vib = min(1.0, max(0.0, 1.0 - (g - vthr) / vspan))
        Ag_dc = dcb + g * abd + vib * dcv
        dP = max(P - Po, 0.0)
        Ug_dc = Ag_dc * np.sqrt(dP)
        Aout = Amin + nA[0] * 0.5
        Uo = Aout * np.sqrt(max(Po, 0.0))
        Po += (Ug_dc - Uo) * porate
        if Po < 0.0:
            Po = 0.0
        if Po > P:
            Po = P
        wan += (nz1 - wan) * 0.0006; wan2 += (wan - wan2) * 0.002
        ph += ff * (1.0 + wan2 * drift) * jit / FS
        if ph >= 1.0:
            ph -= 1.0
            rs = _xs(rs); r1 = (rs >> np.uint64(11)) * (1.0 / 9007199254740992.0) * 2 - 1
            rs = _xs(rs); r2 = (rs >> np.uint64(11)) * (1.0 / 9007199254740992.0) * 2 - 1
            jit = 1.0 + r1 * g_jit
            shim = 1.0 + r2 * g_shim
        oq = min(0.98, max(0.15, oq0 - oqk * te))
        sk = min(0.95, max(0.08, sk0 + skk * te))
        pulse = 0.0
        if ph < oq:
            x = ph / oq
            if x < sk:
                pulse = 0.5 * (1 - np.cos(np.pi * x / sk))
            else:
                pulse = np.cos(0.5 * np.pi * (x - sk) / (1 - sk))
                pulse = pulse ** max(0.1, cp0 + cpk * te)
        Ag = leak + g * abd + vib * g_vib * shim * pulse
        pin = (R[0] + L[0]) * g_int
        drive = P - Po
        if pin > drive * 0.8:
            pin = drive * 0.8
        if pin < -drive * 0.8:
            pin = -drive * 0.8
        Ut = Ag * np.sqrt(max(drive - pin, 0.0))
        U += (Ut - U) * inert
        gn1 += (nz1 - gn1) * 0.38; gn2 += (gn1 - gn2) * 0.38; gn3 += (gn2 - gn3) * 0.045
        asp = (gn2 - gn3) * Ug_dc * (g_breath + g * 1.2) * g_asp * K_ASP
        gIn = U * 0.9 + asp
        ug[s] = U
        ag[s] = Ag
        tn1 += (nz2 - tn1) * 0.55; tn2 += (tn1 - tn2) * 0.55; tn3 += (tn2 - tn3) * 0.1
        turb = 0.0
        if Amin > 1e-5 and Amin < 0.35:
            vc = Uo / Amin
            k = (vc - tthr) / tspan
            if k > 0:
                if k > 1.0:
                    k = 1.0
                turb = (tn2 - tn3) * k * k * g_turb * np.sqrt(Amin) * K_TURB
        ti = imin + 2 if imin + 2 < n - 1 else n - 2
        yo = 0.0
        for _ in range(2):
            jR[0] = L[0] * (grefl - greflg * g) + gIn
            lipLP += (R[n - 1] - lipLP) * llp
            jL[n] = lipLP * -lrefl
            for i in range(1, n):
                if i == v:
                    continue
                w = refl[i] * (R[i - 1] + L[i])
                jR[i] = R[i - 1] - w; jL[i] = L[i] + w
            nL0 = nL[0]
            jL[v] = rl * R[v - 1] + (1 + rl) * (nL0 + L[v])
            jR[v] = rr * L[v] + (1 + rr) * (R[v - 1] + nL0)
            njR[0] = rn * nL0 + (1 + rn) * (L[v] + R[v - 1])
            jR[ti] += turb
            for i in range(n):
                R[i] = jR[i] * loss[i]; L[i] = jL[i + 1] * loss[i]
            njL[nn] = nR[nn - 1] * -nref
            for i in range(1, nn):
                w = nrefl[i] * (nR[i - 1] + nL[i])
                njR[i] = nR[i - 1] - w; njL[i] = nL[i] + w
            for i in range(nn):
                nR[i] = njR[i] * nloss; nL[i] = njL[i + 1] * nloss
            yo += R[n - 1] + nR[nn - 1]
        y = yo - yprev; yprev = yo
        lp1 += (y - lp1) * outlp; lp2 += (lp1 - lp2) * outlp
        hp = 0.997 * (hp + lp2 - hprev); hprev = lp2
        out[s] = hp
    return out, ug, ag


# ── 설정 정리 ─────────────────────────────────────────────
def _num(x, d):
    try:
        x = float(x)
        return x if math.isfinite(x) else d
    except Exception:
        return d


def loose_bounds(name):
    """'사람 범위 밖 허용' 실험용 넓은 범위."""
    if name.startswith('v.'):
        return 0.0, 1.0
    if name.startswith('c.'):
        nm = name.split('.')[2]
        return G.CB[nm]
    lo, hi = G.GLOBAL[name[2:]][1:]
    span = hi - lo
    return max(0.0, lo - span * .75), hi + span * .75


def settle(cfg):
    """프론트에서 온 설정(dict) → (p, body, shape 배열, extra, noise_k)"""
    cfg = cfg or {}
    base, saved_body = G.load_params() if cfg.get('base') == 'soma' else (G.default_params(), dict(G.BODY))
    p = dict(base)
    for k, v in (cfg.get('params') or {}).items():
        if k in p:
            p[k] = _num(v, p[k])
    if cfg.get('unbounded'):
        p = {k: float(min(max(v, loose_bounds(k)[0]), loose_bounds(k)[1])) for k, v in p.items()}
    else:
        p = G.clip(p)
    b = dict(saved_body)
    for k, (lo, hi) in BODY_RANGE.items():
        b[k] = float(min(max(_num((cfg.get('body') or {}).get(k, b.get(k, G.BODY[k])), G.BODY[k]), lo), hi))
    sh_in = cfg.get('shape') or {}
    sh = np.array([min(max(_num(sh_in.get(s[0], s[1]), s[1]), s[2]), s[3]) for s in SHAPE], np.float64)
    ex_in = cfg.get('extra') or {}
    ex = {e[0]: float(min(max(_num(ex_in.get(e[0], e[1]), e[1]), e[2]), e[3])) for e in EXTRA}
    nk_in = cfg.get('noise_k') or {}
    nk = {k: float(min(max(_num(nk_in.get(k, d), d), lo), hi)) for k, d, lo, hi, *_ in NOISE}
    return p, b, sh, ex, nk


def _gains(p, nk):
    return np.array([p['g.g_asp'], p['g.g_turb'], p['g.g_vib'], p['g.g_breath'], p['g.g_jit'], p['g.g_shim'], p['g.g_int'],
                     nk['asp'], nk['turb']], np.float64)


def _apply_extra(c, ex):
    F = len(c['f0'])
    t = np.arange(F) / (FS / HOP)
    f0 = c['f0'] * ex['f0_scale']
    if ex['trem_depth'] > 0:
        f0 = f0 * (1 + ex['trem_depth'] * np.sin(2 * np.pi * ex['trem_rate'] * t))
    c['f0'] = np.clip(f0, 30.0, 2000.0)
    c['vel'] = np.clip(c['vel'] + ex['nasal_add'], 0, 1)
    c['glo'] = np.clip(c['glo'] + ex['glo_add'], 0, 1)
    c['tense'] = np.clip(c['tense'] + ex['tense_add'], 0, 1)
    c['ps'] = np.clip(c['ps'] * ex['ps_scale'], 0, 1.5)
    return c


# ── 모음 지속 실험(성대·성도를 시간에 따라 직접 바꿔 보기) ─────────────
def build_sustain(p, body, o):
    v1 = o.get('vowel', 'a') if o.get('vowel') in G.VOWELS else 'a'
    v2 = o.get('vowel2') if o.get('vowel2') in G.VOWELS else None
    dur = min(max(_num(o.get('dur'), 1.6), .3), 8.0)
    t0 = .12
    t1 = t0 + dur
    total = t1 + .3
    FR = FS / HOP
    F = int(total * FR) + 2
    tt = np.arange(F) / FR
    sc = G.Score()
    if v2:
        mid = t0 + dur * min(max(_num(o.get('morph_at'), .5), .05), .95)
        for k, val in G.vowel_tv(p, v1).items():
            sc.add(k, val, 0, mid, 1.0)
        for k, val in G.vowel_tv(p, v2).items():
            sc.add(k, val, mid, total, 1.0)
    else:
        for k, val in G.vowel_tv(p, v1).items():
            sc.add(k, val, 0, total, 1.0)
    tvs = G.tract_motion(sc, F, p['g.stiff'])
    n = n_segments(body['tract_cm'])
    diam = G.area_function(tvs, n)
    u = np.clip((tt - t0) / dur, 0, 1)
    lin = lambda a, b: _num(a, 0) + (_num(b, 0) - _num(a, 0)) * u
    f0a = _num(o.get('f0a'), body['f0']); f0b = _num(o.get('f0b'), f0a)
    curve = o.get('f0_curve', 'linear')
    if curve == 'log':
        f0 = f0a * (f0b / max(f0a, 1)) ** u
    elif curve == 'arch':
        f0 = f0a + (f0b - f0a) * u + (f0b + f0a) * .06 * np.sin(np.pi * u)
    else:
        f0 = f0a + (f0b - f0a) * u
    vd = _num(o.get('vib_depth'), 0.0)
    if vd > 0:
        f0 = f0 * (1 + vd * np.clip((tt - t0 - .25) * 3, 0, 1) * np.sin(2 * np.pi * _num(o.get('vib_rate'), 5.5) * tt))
    ps_lv = _num(o.get('ps'), p['g.ps'])
    ps = np.interp(tt, [0, t0 - .06, t0 + .02, t1, t1 + .08, total], [0, 0, ps_lv, ps_lv * .92, 0, 0])
    ps = np.convolve(ps, np.ones(9) / 9, mode='same')
    glo = lin(o.get('glo_a', .06), o.get('glo_b', o.get('glo_a', .06)))
    glo = np.where(tt < t0 - .03, .5, glo)                 # 소리 내기 전: 숨 쉬는 자세
    glo = np.where(tt > t1 + .05, .5, glo)
    glo = np.convolve(glo, np.ones(7) / 7, mode='same')
    ta = _num(o.get('tense_a'), p['g.tense'])
    tense = lin(ta, o.get('tense_b', ta))
    na = _num(o.get('nasal_a'), 0)
    vel = lin(na, o.get('nasal_b', na))
    return dict(diam=np.ascontiguousarray(diam), vel=np.clip(vel, 0, 1), glo=np.clip(glo, 0, 1), f0=np.clip(f0, 30, 2000),
                ps=ps, tense=np.clip(tense, 0, 1), tvs=tvs, total=total,
                sylls=[(G.VHANGUL[v1] + (('→' + G.VHANGUL[v2]) if v2 else ''), t0, t1)],
                pron=G.VHANGUL[v1] + (('→' + G.VHANGUL[v2]) if v2 else ''))


def render(cfg, o):
    """→ (파형 float32, 성문 흐름, 성문 넓이, 제어 dict, 사용한 설정)"""
    p, body, sh, ex, nk = settle(cfg)
    mode = o.get('mode', 'speak')
    if mode == 'sustain':
        c = build_sustain(p, body, o)
    else:
        text = str(o.get('text') or '').strip() or '아'
        c = G.build(text, p, body, 'sing' if mode == 'sing' else 'speak', str(o.get('notes') or ''),
                    int(_num(o.get('bpm'), 110)), int(_num(o.get('key'), 0)))
    c = _apply_extra(c, ex)
    seed = int(_num(o.get('seed'), 1))
    if seed < 0:
        seed = int(np.random.randint(1, 10 ** 6))
    y, U, Ag = synth_ex(c['diam'], c['vel'], c['glo'], c['f0'], c['ps'], c['tense'], _gains(p, nk), sh, seed)
    y = np.nan_to_num(y)
    pk = float(np.max(np.abs(y))) + 1e-9
    gain = float(o.get('gain', .9))
    if o.get('normalize', True):
        y = y / pk * gain
    return y.astype(np.float32), U, Ag, c, dict(p=p, body=body, shape=dict(zip(SHAPE_KEYS, sh.tolist())), extra=ex, noise_k=nk,
                                                  seed=seed, peak=pk, n_seg=n_segments(body['tract_cm']),
                                                  tract_cm_real=n_segments(body['tract_cm']) * SEG_CM)


def vowel_shape(cfg, vowel):
    """모음 하나의 정지 성도 모양(지름) — 사이드바 미리보기용"""
    p, body, *_ = settle(cfg)
    v = vowel if vowel in G.VOWELS else 'a'
    sc = G.Score()
    for k, val in G.vowel_tv(p, v).items():
        sc.add(k, val, 0, 1, 1.0)
    F = 120
    tvs = G.tract_motion(sc, F, p['g.stiff'])
    d = G.area_function(tvs[-1:], n_segments(body['tract_cm']))[0]
    return [round(float(x), 3) for x in d]


def schema():
    cur, cur_body = G.load_params()
    d0 = G.default_params()
    params = []
    for k in d0:
        lo, hi = G.bounds(k)
        llo, lhi = loose_bounds(k)
        kind, grp, nm = k.split('.')[0], k.split('.')[1], k.split('.')[-1]
        if kind == 'g':
            lab, desc = GLOBAL_LABEL.get(grp, (grp, ''))
            group = GLOBAL_GROUP.get(grp, 'prosody')
        elif kind == 'v':
            lab, desc = dict((a, b) for a, b, _ in VOWEL_PARAM)[nm], dict((a, c) for a, _, c in VOWEL_PARAM)[nm]
            group = 'vowel'
        else:
            lab, desc = dict((a, b) for a, b, _ in CONS_PARAM)[nm], dict((a, c) for a, _, c in CONS_PARAM)[nm]
            group = 'cons'
        params.append(dict(key=k, kind=kind, owner=grp, name=nm, label=lab, desc=desc, group=group, default=d0[k],
                           soma=cur[k], lo=lo, hi=hi, llo=llo, lhi=lhi))
    return dict(
        params=params,
        shape=[dict(key=s[0], default=s[1], lo=s[2], hi=s[3], group=s[4], label=s[5], desc=s[6]) for s in SHAPE],
        extra=[dict(key=e[0], default=e[1], lo=e[2], hi=e[3], label=e[4], desc=e[5]) for e in EXTRA],
        noise=[dict(key=k, default=d, lo=lo, hi=hi, label=l, desc=ds, soma=G.NOISE_K[k]) for k, d, lo, hi, l, ds in NOISE],
        body=dict(default=dict(G.BODY), soma=cur_body, range=BODY_RANGE, seg_cm=SEG_CM),
        vowels=[dict(key=v, hangul=G.VHANGUL[v], ref=VOWEL_REF[v]) for v in G.VOWELS],
        cons=[dict(key=k, hangul=G.CNAME[k]) for k in G.CKEYS],
        vowel_param=[dict(key=a, label=b, desc=c) for a, b, c in VOWEL_PARAM],
        cons_param=[dict(key=a, label=b, desc=c) for a, b, c in CONS_PARAM],
    )


def warm():
    F, n = 40, 29
    synth_ex(np.ones((F, n)), np.zeros(F), np.zeros(F) + .1, np.zeros(F) + 300, np.zeros(F) + .8, np.zeros(F) + .5,
             np.array([1., 1., .12, .15, .006, .05, .3, .03, .1]), np.array([s[1] for s in SHAPE], np.float64), 1)
