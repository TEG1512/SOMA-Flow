# 데이터 카드

**학습 데이터와 특정 코퍼스 전처리·수집 스크립트는 공개하지 않습니다.**
재현하려는 경우 아래 규격에 맞춘 자체 데이터를 준비해야 하며, 핵심 규격 함수는 `soma_flow/data/audio_spec.py`에 정의되어 있습니다.

## 규모 (SOMA-Flow 연구 기준)
- 발성기관 지표 추출 대상: **693,451개 클립**
- S1 학습 문장 수(원천별): 스튜디오 말하기 206,234 · 노래(SVS) 102,700 · 한국어 구어 68,775 · 방송 구어 44,672 · 영어 29,964 · 중국어 22,575 · 일본어 17,700 · 감정 7,834 · 베트남어 2,139 · 비언어 2,084 · 태국어 1,801

## 종류 (일반화 분류)
- 한국어 다화자 낭독·구어·감정 음성 코퍼스
- 다국어(영어·일본어·중국어 등) 음성 코퍼스
- 악보가 포함된 다국어 노래 코퍼스(SVS)
- 노래 음색 변환용 보컬 구절
- 기준 음성 합성 데이터(자기 데이터)

## 전처리 형식 및 파일 규격

### 1. 클립 단위 `.npz` 파일
각 발화/구절 클립은 다음 키를 가진 NumPy `.npz` 파일로 저장합니다.
- `mel`: `float16`, shape `(F, 128)` — 44.1kHz, NFFT 2048, hop 512(약 11.61ms), BigVGAN-v2 호환 128밴드 로그 멜 스펙트로그램
- `f0`: `float16`, shape `(F,)` — 기본주파수(Hz), 무성 구간 `0` (유성 기준 `f0 > 50Hz`)
- `wav` *(선택, S3 보코더 이어 학습용)*: `int16`, 44.1kHz mono 파형

### 2. 메타데이터 `manifest.jsonl`
데이터 디렉터리마다 JSON Lines 형식으로 각 클립의 메타데이터를 기록합니다.
```json
{"id": "clip_0001", "path": "/path/to/clip_0001.npz", "text": "발화 문장", "spk": "spk_001", "nf": 240, "emo": 0, "inten": 0, "style": 0, "band": 128}
```
- 협대역 녹음(예: 16kHz)은 `band`에 유효 멜 대역 수(`HI_BIN = 95`)를 적어 상위 대역 손실을 제외합니다.

### 3. 화자 몸 벡터 `body_vectors.json`
`{"spk_001": [258개 float], ...}` 형식이며, `soma_flow.data.audio_spec.body_vec(mel_voiced, logf0)`로 계산합니다.
- `[0:128]` 유성 프레임 멜 평균 · `[128:256]` 유성 프레임 멜 표준편차 · `[256]` 로그 F0 평균 · `[257]` 로그 F0 표준편차

### 4. 발성기관 지표 (`artic_v8`)
`python -m soma_flow.articulatory.features extract`가 위 `.npz`에서 자동 생성합니다.
- 클립별 `(F, 10)` `float16` `.npy` (채널: `vtl, F1, F2, F3, h1h2, tilt, aper, nasal, ps, voiced`)
- 정규화 통계 `stats.json`: 무작위 6,000개 클립 기준 채널별 평균·표준편차

## 환경변수 매핑 (`soma_flow/data/audio_spec.py`)
| 변수 | 기본 위치 | 용도 |
|---|---|---|
| `SOMA_DATA_ROOT` | `./data` | 전체 데이터 루트 |
| `SOMA_SPEECH_DIR` | `$SOMA_DATA_ROOT/speech` | 기본 다화자 말하기 (`manifest.jsonl`, `body_vectors.json`) |
| `SOMA_COLLOQ_DIR` | `$SOMA_DATA_ROOT/colloquial` | 협대역 구어 데이터 (`band = 95`) |
| `SOMA_MULTI_DIR` | `$SOMA_DATA_ROOT/multilingual` | 다국어·감정 데이터 |
| `LUNA_SING_DIR` | `$SOMA_DATA_ROOT/singing` | 노래 커버·음높이 색인 데이터 |

## 이용 조건
각 학습 데이터는 원 제공처의 약관을 따릅니다. 본 저장소에는 원본 오디오, 전처리된 특징, 학습 화자의 몸 벡터, 학습된 가중치가 모두 포함되어 있지 않습니다.
