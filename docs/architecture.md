# 구조

## 합성 경로
| 단계 | 파일 | 하는 일 |
|---|---|---|
| 텍스트 | `text/ipa.py` | 문장 → IPA 음소 + panphon 48차원 조음 특징 |
| Speaker | `models/speaker.py` (`models/speaker_core.py` 확장) | 인코더 6층 → 운율 단계(ProsodyFlow: 길이·음높이·세기) → 디코더 6층 → 대략의 멜. 512차원 |
| 발성기관 입구 | `models/speaker.py` | 17차원(궤적 10 + 상수 5 + 마스크 2)을 음소 단위로 평균 내 운율 단계 앞에 더함. 출력층 0 초기화 |
| 음표 입구 | `models/speaker.py` | 악보 합성(SVS) 때 음표 높이를 같은 위치에 더함 |
| flow 디코더 | `models/unified_flow.py`, `models/flow.py` | PitchFlow(음높이 곡선) + MelFlow 본체 12층. 말하기·노래가 본체를 공유 |
| 노래 입구 | `models/unified_flow.py`, `models/singing.py` | 커버: 원곡 보컬의 Whisper 특징 + RMVPE 음높이 + 몸 벡터(노래 전용 256차원 → 512) + 발성기관 상수 |
| 보코더 | `models/vocoder.py` | BigVGAN-v2 44.1 kHz, flow 출력에 맞춰 이어 학습 |

## 입력 두 가지
| | 몸 벡터 | 발성기관 상수 |
|---|---|---|
| 크기 | 258 (멜 평균 128 + 표준편차 128 + 음높이 2) | 5 (성도 길이, H1−H2, 음원 기울기, 숨 섞임, 비강) |
| 성격 | 소리의 결과를 잰 통계, 화자의 바탕 음색 | 그 소리를 낸 몸 상태를 추정한 값, 이름 붙은 조절 축 |

## 발성기관 지표 추출 (`articulatory/features.py`, `features_torch.py`)
128밴드 로그 멜 → 필터뱅크 의사역행렬로 선형 스펙트럼 근사 → 켑스트럼 리프터링(30계수)으로 성도 포락선 분리 → 12차 LPC 포먼트.
고음 보호: `F1 < 1.4·f0`면 포먼트 무효, `F1 < 2.2·f0`면 H1−H2 무효.
프레임별 10채널: `vtl`, `F1`, `F2`, `F3`, `h1h2`, `tilt`, `aper`, `nasal`, `ps`, `voiced`.

## 물리 엔진 연결 (`articulatory/physics_bridge.py`)
물리 엔진(`physics/engine.py`)의 소리는 출력에 쓰지 않습니다. 기준 설정과의 차이만 넘깁니다.
- 말하기: 엔진 소리에서 잰 몸 벡터 258차원의 차이와 보정된 발성기관 상수 5개 (`synthesis/voice_service.py`의 `phys_body`)
- 노래 커버: 보정된 발성기관 상수 5개만 (`synthesis/cover_job.py`)

발성기관 상수 중 추정기로 재면 틀어지는 세 채널은 엔진 설정값으로 계산합니다.
- 성도 길이: 엔진의 실제 성도 길이
- 비강: 연구개 열림 × 보정 기울기
- 성대 긴장: 적용된 긴장 × 보정 기울기 (58점, `r = −0.74`로 측정. `physics_bridge.py calibrate`의 4단계 sweep과는 다른 별도 재측정값으로, 음높이 4단계 × 입력 4종(모음 아·에·오 + 혼합 문장 1개) × 긴장 5단계 중 유효 58/80점)

## 학습 단계 (`pipeline/run_v8.py`)
| 단계 | 내용 |
|---|---|
| S0b | 693,451개 클립에서 발성기관 지표 추출 및 정규화 통계 계산 |
| S1 | Speaker 300k. 궤적 30%·기관 입력 15%·몸 벡터 15% 숨김, 디코더 중간층 되맞히기 손실(0.2) |
| S2 | 통합 flow 90k (Speaker 고정). 말하기 + 커버 40% + SVS 20%. 노래 전용 `gemb` 분리 구조 적용 |
| S3 | MelFlow + BigVGAN 이어 학습 20k. 기관 입력은 상수만 85%, 없음 15% |
| S4 | safetensors 묶기 |
| S5-S6 | 말하기·노래 벤치마크 및 SVS 시험곡 생성 |
| S7 | 인과 개입 시험 (`evaluation/causal_intervention.py`). 연구 실행 기록에는 판정 단계 뒤의 S8로 남아 있습니다 |

> S1·S2는 연구에서 이전 세대 체크포인트에서 이어 학습했습니다(README의 재현성 안내 참고). `unified_flow.py`의 환경변수 기본값은 이전 설정이며, 최종 설정은 `run_v8.py`의 `ENV`가 덮어씁니다.
