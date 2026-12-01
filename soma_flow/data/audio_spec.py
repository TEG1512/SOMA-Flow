"""오디오·특징 규격 및 데이터 디렉터리 경로 상수.

공개 저장소에는 원본 데이터셋과 코퍼스별 수집·전처리 스크립트가 포함되지 않습니다.
자체 데이터로 재현할 때 필요한 핵심 규격(샘플레이트·멜·몸 벡터 계산)과 경로 설정만 제공합니다.
자세한 데이터 형식은 docs/data_card.md 를 참고하세요.
"""
import os

import numpy as np

from soma_flow.paths import SOMA_DATA_ROOT

# 공통 오디오·멜 규격 (BigVGAN-v2 44.1kHz 128밴드 멜 기준)
SR = 44100
N_FFT = 2048
HOP = 512
N_MELS = 128
FP = HOP / SR * 1000.0   # 프레임 간격 (ms, 약 11.61ms)
HI_BIN = 95              # 16kHz 협대역 녹음이 담는 멜 대역 수 (약 7.6kHz 아래)

# 전처리 완료 데이터 폴더 (환경변수로 재지정 가능)
SPEECH_DIR = os.environ.get("SOMA_SPEECH_DIR", os.path.join(SOMA_DATA_ROOT, "speech"))
COLLOQ_DIR = os.environ.get("SOMA_COLLOQ_DIR", os.path.join(SOMA_DATA_ROOT, "colloquial"))
MULTI_DIR = os.environ.get("SOMA_MULTI_DIR", os.environ.get("LUNA_V5_DIR", os.path.join(SOMA_DATA_ROOT, "multilingual")))
EXTRA_DIR = os.environ.get("SOMA_EXTRA_DIR", os.path.join(SOMA_DATA_ROOT, "extra"))
SING_DIR = os.environ.get("LUNA_SING_DIR", os.path.join(SOMA_DATA_ROOT, "singing"))


def body_vec(mel_voiced, logf0):
    """화자 몸 벡터 (258차원) 계산.

    Args:
        mel_voiced: 유성 프레임의 128밴드 로그 멜 스펙트로그램, shape (N, 128).
        logf0: 같은 유성 프레임의 로그 기본주파수 ln(F0), shape (N,).

    Returns:
        float32 ndarray, shape (258,):
          [0:128]   유성 구간 멜 평균
          [128:256] 유성 구간 멜 표준편차
          [256]     로그 음높이 평균
          [257]     로그 음높이 표준편차
    """
    return np.concatenate([
        mel_voiced.mean(0),
        mel_voiced.std(0),
        [logf0.mean(), logf0.std()],
    ]).astype(np.float32)
