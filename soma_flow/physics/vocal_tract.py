"""소마의 몸: 공기역학 + 음향 성도 합성기 (numba JIT).

이전(브라우저) 엔진과 다른 점
  - 성대 소리를 '정해진 파형'으로 넣지 않는다. 폐 압력(ps) · 성문 넓이 · 입안 공기압(Po)으로 성대를 지나는
    공기 흐름을 매 샘플 계산하고, 그 흐름이 성도 안의 음압과 서로 영향을 주고받는다(소스-성도 상호작용).
  - 입을 막으면 입안 압력이 차올라 성대 울림이 저절로 잦아들고, 여는 순간 파열 잡음이 저절로 난다.
  - 좁아진 곳의 공기 속도에서 난류(마찰·기식 잡음)가 저절로 생긴다. ㅅ·ㅎ 을 따로 '잡음 켜기'로 만들지 않는다.
  - 성도 벽 손실은 좁은 관일수록 커진다(점성·벽 진동 근사). 입술에서는 주파수에 따라 방사된다.
단위는 정규화 단위다(압력 0~1, 넓이 cm² 근사)."""
import numpy as np
from numba import njit

FS = 44100
SEG_CM = 35000.0 / (2 * FS)
HOP = 110            # 제어 프레임 간격(샘플) ≈ 2.5ms


def n_segments(tract_cm):
    return max(18, int(round(tract_cm / SEG_CM)))


@njit(cache=True, fastmath=True, nogil=True)
def _xorshift(s):
    s ^= (s << np.uint64(13)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    s ^= s >> np.uint64(7)
    s ^= (s << np.uint64(17)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return s


@njit(cache=True, fastmath=True, nogil=True)
def synth(diam, vel, glo, f0, ps, tense, gains, seed):
    """diam: (F, n) 성도 지름(성대→입술) · vel/glo/f0/ps/tense: (F,) 제어 프레임
       gains: [기식, 난류, 성대 진동 크기, 숨 섞임, 지터, 시머, 성대 상호작용]
       반환: float32 파형"""
    F, n = diam.shape
    N = (F - 1) * HOP
    out = np.zeros(N, np.float32)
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
    rs = np.uint64(seed * 2654435761 + 12345)
    g_asp, g_turb, g_vib, g_breath, g_jit, g_shim, g_int = gains[0], gains[1], gains[2], gains[3], gains[4], gains[5], gains[6]
    K_ASP, K_TURB = gains[7], gains[8]          # 사람 기준(자음/모음 크기 비)으로 보정한 잡음 세기
    ph = 0.0; U = 0.0; Po = 0.0; jit = 1.0; shim = 1.0
    lipLP = 0.0; yprev = 0.0; lp1 = 0.0; lp2 = 0.0; hp = 0.0; hprev = 0.0
    tn1 = 0.0; tn2 = 0.0; gn1 = 0.0; gn2 = 0.0; gn3 = 0.0; tn3 = 0.0
    imin = n - 1; Amin = 1.0; rl = 0.0; rr = 0.0; rn = 0.0
    wan = 0.0; wan2 = 0.0
    for s in range(N):
        fr = s // HOP
        a = (s - fr * HOP) / HOP
        if s % 2 == 0:
            # 성도 모양 갱신(프레임 사이 선형 보간) + 손실 + 가장 좁은 곳 — 촘촘히 갱신해야
            # 거의 닫힌 입술처럼 넓이가 아주 작을 때 반사 계수가 계단처럼 튀며 '찰칵' 하지 않는다
            Amin = 1e9
            for i in range(n):
                d = diam[fr, i] * (1 - a) + diam[fr + 1, i] * a
                if d < 0.0:
                    d = 0.0
                A[i] = d * d + 3e-4          # 완전히 닫혀도 아주 미세하게 샌다(실제 조직처럼) → 반사 계수 특이점 제거
                if i > 2 and A[i] < Amin:
                    Amin = A[i]; imin = i
                lo = 1.0 - 0.0016 / max(d, 0.12)
                loss[i] = lo
            for i in range(1, n):
                sm = A[i - 1] + A[i]
                refl[i] = (A[i - 1] - A[i]) / sm
            vd = vel[fr] * (1 - a) + vel[fr + 1] * a
            nA[0] = (0.01 + vd * 0.55) ** 2
            nrefl[1] = (nA[0] - nA[1]) / (nA[0] + nA[1])
            aa = A[v - 1]; bb = A[v]; cc = nA[0]; sm = aa + bb + cc + 1e-9
            rl = (2 * aa - sm) / sm; rr = (2 * bb - sm) / sm; rn = (2 * cc - sm) / sm
        g = glo[fr] * (1 - a) + glo[fr + 1] * a
        P = ps[fr] * (1 - a) + ps[fr + 1] * a
        te = tense[fr] * (1 - a) + tense[fr + 1] * a
        ff = f0[fr] * (1 - a) + f0[fr + 1] * a
        # ── 노이즈원 ──
        rs = _xorshift(rs); nz1 = (rs >> np.uint64(11)) * (1.0 / 9007199254740992.0) * 2 - 1
        rs = _xorshift(rs); nz2 = (rs >> np.uint64(11)) * (1.0 / 9007199254740992.0) * 2 - 1
        # ── 직류 공기역학: 폐 → 성문 → 입안 → (좁은 곳/코) → 밖 ──
        vib = min(1.0, max(0.0, 1.0 - (g - 0.32) / 0.3))          # 성문이 많이 벌어지면 성대가 떨지 않는다
        Ag_dc = 0.015 + g * 0.45 + vib * 0.06
        dP = max(P - Po, 0.0)
        Ug_dc = Ag_dc * np.sqrt(dP)
        Aout = Amin + nA[0] * 0.5
        Uo = Aout * np.sqrt(max(Po, 0.0))
        Po += (Ug_dc - Uo) * 0.0045
        if Po < 0.0:
            Po = 0.0
        if Po > P:
            Po = P
        # ── 성대 진동(넓이 파형) + 흐름 상호작용 ──
        wan += (nz1 - wan) * 0.0006; wan2 += (wan - wan2) * 0.002
        ph += ff * (1.0 + wan2 * 0.03) * jit / FS
        if ph >= 1.0:
            ph -= 1.0
            rs = _xorshift(rs); r1 = (rs >> np.uint64(11)) * (1.0 / 9007199254740992.0) * 2 - 1
            rs = _xorshift(rs); r2 = (rs >> np.uint64(11)) * (1.0 / 9007199254740992.0) * 2 - 1
            jit = 1.0 + r1 * g_jit
            shim = 1.0 + r2 * g_shim
        oq = 0.75 - 0.25 * te                                     # 느슨할수록 오래 열림(부드러움)
        sk = 0.62 + 0.12 * te                                     # 열림 쪽 비대칭
        pulse = 0.0
        if ph < oq:
            x = ph / oq
            if x < sk:
                pulse = 0.5 * (1 - np.cos(np.pi * x / sk))
            else:
                pulse = np.cos(0.5 * np.pi * (x - sk) / (1 - sk))
                pulse = pulse ** (1.0 + 1.5 * te)                 # 긴장하면 빨리 닫힘(밝은 소리)
        Ag = 0.012 + g * 0.45 + vib * g_vib * shim * pulse
        pin = (R[0] + L[0]) * g_int
        drive = P - Po
        if pin > drive * 0.8:
            pin = drive * 0.8
        if pin < -drive * 0.8:
            pin = -drive * 0.8
        Ut = Ag * np.sqrt(max(drive - pin, 0.0))
        U += (Ut - U) * 0.3                                        # 성문 공기의 관성 → 흐름 파형이 기울고 부드러워짐
        # 성문 난류(기식·숨소리): 흐름이 클수록, 성문이 벌어질수록
        # 성문 난류: 0.3~4kHz 대역(사람의 기식 잡음은 날카로운 백색 잡음이 아니다) · 세기는 흐름 × 성문 벌림
        gn1 += (nz1 - gn1) * 0.38; gn2 += (gn1 - gn2) * 0.38; gn3 += (gn2 - gn3) * 0.045
        asp = (gn2 - gn3) * Ug_dc * (g_breath + g * 1.2) * g_asp * K_ASP
        gIn = U * 0.9 + asp
        # 좁은 곳 난류(마찰·파열): 공기 속도가 임계를 넘으면 생긴다
        tn1 += (nz2 - tn1) * 0.55; tn2 += (tn1 - tn2) * 0.55; tn3 += (tn2 - tn3) * 0.1
        turb = 0.0
        if Amin > 1e-5 and Amin < 0.35:
            vc = Uo / Amin
            k = (vc - 0.35) / 1.2
            if k > 0:
                if k > 1.0:
                    k = 1.0
                turb = (tn2 - tn3) * k * k * g_turb * np.sqrt(Amin) * K_TURB
        ti = imin + 2 if imin + 2 < n - 1 else n - 2
        # ── 음향 성도(Kelly-Lochbaum, 반 샘플 2번) + 코 ──
        yo = 0.0
        for _ in range(2):
            jR[0] = L[0] * (0.78 - 0.6 * g) + gIn
            lipLP += (R[n - 1] - lipLP) * 0.55
            jL[n] = lipLP * -0.86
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
            njL[nn] = nR[nn - 1] * -0.85
            for i in range(1, nn):
                w = nrefl[i] * (nR[i - 1] + nL[i])
                njR[i] = nR[i - 1] - w; njL[i] = nL[i] + w
            for i in range(nn):
                nR[i] = njR[i] * 0.995; nL[i] = njL[i + 1] * 0.995
            yo += R[n - 1] + nR[nn - 1]
        # 입술 방사(미분) + 부드러운 저역통과 + 직류 제거
        y = yo - yprev; yprev = yo
        lp1 += (y - lp1) * 0.7; lp2 += (lp1 - lp2) * 0.7
        hp = 0.997 * (hp + lp2 - hprev); hprev = lp2
        out[s] = hp
    return out


def warm():
    """첫 호출 JIT 컴파일(수 초)을 미리 해 둔다."""
    F, n = 40, 29
    synth(np.ones((F, n)), np.zeros(F), np.zeros(F) + .1, np.zeros(F) + 300, np.zeros(F) + .8, np.zeros(F) + .5,
          np.array([1., 1., .12, .15, .006, .05, .3, .03, .1]), 1)
