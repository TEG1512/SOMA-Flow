"""소마의 몸(발성 기관) 매개변수 → 멜 포락선(공명) 변형. 학습 없이 합성 직후에 적용한다.

왜 필요한가: 말하는 법 모델은 성인 화자들로 배워서, 몸 벡터를 학습 범위(±2.5 표준편차) 밖으로 밀어도 공명이 거의 안 움직였다
(실측: 공명 배율 1.22 → 1.46 에서도 F1·F2 변화 1% 미만). 그래서 그린 멜을 '포락선(입·목 모양) + 배음(성대)' 으로 나누고
포락선만 몸 치수에 맞게 주파수 방향으로 옮긴다. 배음 위치(음높이)는 그대로라 변조음처럼 들리지 않는다.

매개변수(cm 는 대략치. 아래 키별 표는 소아·청소년 성도 발달 연구의 일반적 경향을 근사한 값이며 정밀 측정치가 아니다)
  vtl_cm       성도 전체 길이(성대 → 입술). 짧을수록 모든 공명이 올라간다.
  pharynx_cm   인두(목 안쪽) 길이. 어릴수록 입 안보다 인두가 상대적으로 짧다 → 주로 F1 쪽.
  tongue_cm    혀·구강 길이. 짧을수록 F2·F3(혀 앞뒤로 정해지는 공명)가 올라간다.
  lip_round    입술 내밀기·둥글리기(0~1). 클수록 공명이 전체적으로 조금 내려가고 어두워진다.
  jaw_open     턱 벌림 버릇(-1~1). 클수록 F1 이 올라가 밝고 또랑또랑하다.
  vowel_space  모음 공간 넓이(1=그대로). 크면 모음끼리 더 또렷하게 구별된다(어린 화자는 넓은 편).
  breath_db    숨 섞임(고역 4kHz 위 포락선 dB). 어린 목소리는 숨이 조금 더 섞인다.
  smile        웃는 입(0~1). 입술을 옆으로 펴서 F2·F3 가 오르고 밝아진다.
  tongue_front 앞쪽 혀 버릇(0~1). F2 가 올라 또랑또랑하고 애교 섞인 소리.
  f0_hz        평소 말하는 높이(합성의 기준 음역으로 쓴다).
기준(학습 화자 = 음높이 높은 성인 여성 평균): 성도 14.6cm, 인두 6.4cm, 혀·구강 8.2cm."""
import numpy as np
import torch

REF = dict(vtl_cm=14.6, pharynx_cm=6.4, tongue_cm=8.2)

# 키(cm) → 대략적 몸 치수 (근사)
_TABLE = [  # 키, 성도, 인두, 혀·구강, 말소리 높이
    (130, 12.0, 4.6, 7.4, 290),
    (140, 12.6, 4.9, 7.7, 280),
    (150, 13.3, 5.3, 8.0, 265),
    (160, 14.6, 6.4, 8.2, 230),
]


def from_height(h, **over):
    t = np.array(_TABLE, np.float64)
    vtl, ph, tg, f0 = (float(np.interp(h, t[:, 0], t[:, i])) for i in (1, 2, 3, 4))
    p = dict(height_cm=h, vtl_cm=vtl, pharynx_cm=ph, tongue_cm=tg, lip_round=0.15, jaw_open=0.2,
             vowel_space=1.12, breath_db=1.5, f0_hz=f0)
    p.update(over)
    return p


def _mel_hz():
    import librosa
    from soma_flow.models.vocoder import hparams
    h = hparams()
    return librosa.mel_frequencies(h.num_mels + 2, fmin=h.fmin, fmax=h.fmax or h.sampling_rate / 2)[1:-1]


_F = None


def warp_curve(p):
    """주파수마다 공명을 몇 배 옮길지(>1 = 올림)."""
    f = _mel_hz()
    s_all = REF["vtl_cm"] / p["vtl_cm"]
    # 인두가 짧으면 F1(약 300~900Hz)이, 혀·구강이 짧으면 F2·F3(1.2~3.5kHz)가 더 올라간다
    s_low = s_all * (REF["pharynx_cm"] / p["pharynx_cm"]) ** 0.35
    s_mid = s_all * (REF["tongue_cm"] / p["tongue_cm"]) ** 0.5
    s_low *= 1 + 0.06 * p.get("jaw_open", 0)
    # 웃는 입(입꼬리 올리고 입술을 옆으로 폄): 입술 관이 짧아져 F2·F3 가 오르고 소리가 밝아진다
    sm = p.get("smile", 0)
    s_mid *= 1 + 0.07 * sm
    s_all_hi = s_all * (1 + 0.04 * sm)
    # 앞쪽 혀(혀를 앞으로 내밀어 말하는 버릇): F2 가 오른다(또랑또랑, 애교 섞인 밝음)
    s_mid *= 1 + 0.05 * p.get("tongue_front", 0)
    lip = 1 - 0.05 * p.get("lip_round", 0)
    lf = np.log(np.maximum(f, 1))
    s = np.interp(lf, np.log([250, 900, 1300, 3500, 6000]), [s_low, s_low, s_mid, s_mid, s_all_hi])
    return f, s * lip


def apply(m, voiced, p, keep=22):
    """m: (128,F) 로그 멜 → 몸에 맞게 공명을 옮긴 멜. voiced: (F,) bool"""
    if not p:
        return m
    dev = m.device
    x = m.float().cpu().numpy()
    n = x.shape[0]
    # 포락선 = 주파수 방향 DCT 저차(keep 개), 배음 = 나머지
    k = np.arange(n)
    D = np.cos(np.pi / n * (k[None, :] + .5) * k[:, None])
    c = D @ x
    c[keep:] = 0
    env = (D.T @ c) * (2 / n)
    env += (x - env).mean(0, keepdims=True) * 0      # 크기 보존(아래에서 다시 맞춤)
    fine = x - env
    # 모음 공간 넓히기: 문장 평균 포락선에서 벗어난 정도를 키운다(유성 구간만)
    vs = p.get("vowel_space", 1.0)
    if vs != 1.0 and voiced is not None and np.any(voiced):
        v = np.asarray(voiced[:x.shape[1]], bool)
        mu = env[:, v].mean(1, keepdims=True)
        env[:, v] = mu + (env[:, v] - mu) * vs
    # 주파수 방향 이동: 새 주파수 f 의 포락선 = 원래 f / s(f) 의 값
    f, s = warp_curve(p)
    src = f / s
    out = np.empty_like(env)
    for i in range(env.shape[1]):
        out[:, i] = np.interp(src, f, env[:, i], left=env[0, i], right=env[-1, i])
    # 숨 섞임: 4kHz 위 포락선을 조금 올림
    bd = p.get("breath_db", 0.0)
    if bd:
        out += (np.clip((np.log(f) - np.log(3000)) / np.log(2), 0, 1) * bd / (20 / np.log(10)) / 2)[:, None]
    y = out + fine
    # 프레임 크기 보존(공명을 옮겨도 소리 크기는 그대로)
    e0 = np.log(np.exp(2 * x).mean(0) + 1e-10); e1 = np.log(np.exp(2 * y).mean(0) + 1e-10)
    y += ((e0 - e1) / 2)[None]
    return torch.from_numpy(y.astype(np.float32)).to(dev)


def scale_all(p):
    return REF["vtl_cm"] / p["vtl_cm"]


def apply_full(m, voiced, p):
    """멜 전체(배음+공명)를 몸 크기만큼 주파수 방향으로 옮긴다. 모델은 목표 음높이 / scale_all 로 그려 둔 상태여야 한다.
       부위별(인두·혀·입술) 차이는 전체 배율 주변의 작은 차이로만 반영해 배음 간격이 거의 흐트러지지 않는다."""
    if not p:
        return m
    f, s = warp_curve(p)
    sa = scale_all(p)
    s = sa * (s / sa) ** 0.5                         # 부위별 차이는 절반만(배음 보호)
    x = m.float().cpu().numpy()
    vs = p.get("vowel_space", 1.0)
    src = f / s
    floor = x.min()
    out = np.empty_like(x)
    for i in range(x.shape[1]):
        out[:, i] = np.interp(src, f, x[:, i], left=x[0, i], right=floor)
    if vs != 1.0 and voiced is not None and np.any(voiced):
        v = np.asarray(voiced[:out.shape[1]], bool)
        k = np.arange(out.shape[0]); n = len(k)
        D = np.cos(np.pi / n * (k[None, :] + .5) * k[:, None])
        c = D @ out; c[8:] = 0; env = (D.T @ c) * (2 / n)            # 아주 매끈한 포락선만(배음 영향 없음)
        mu = env[:, v].mean(1, keepdims=True)
        out[:, v] += (env[:, v] - mu) * (vs - 1)
    bd = p.get("breath_db", 0.0)
    if bd:
        out += (np.clip((np.log(f) - np.log(3000)) / np.log(2), 0, 1) * bd / (20 / np.log(10)) / 2)[:, None]
    return torch.from_numpy(out.astype(np.float32)).to(m.device)


# 말투 프리셋: 몸 치수(anatomy) + 말하기 설정(합성 인자)
STYLES = {
    "sweet": dict(anatomy=dict(smile=0.6, tongue_front=0.5, breath_db=4.0, lip_round=0.0, jaw_open=0.1, vowel_space=1.08),
                  register=345, pitch_range=1.9, speed=0.94, energy=-0.06, end_stretch=True),
}


def sweet_text(t):
    """애교형 말끝: 문장 끝 음절을 늘이고(~) 평서문 끝은 살짝 올린다(?) 대신 '~'로 늘이기만. 이미 ~ 가 있으면 그대로."""
    import re
    def f(m):
        s = m.group(1)
        return s if s.endswith("~") else s + "~"
    return re.sub(r"([가-힣]+~?)(?=[.!]?\s*$)", f, t.strip()) if not t.strip().endswith("?") else t
