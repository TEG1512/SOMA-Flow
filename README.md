# SOMA Flow — 발성기관을 좌표로 삼은 음성 합성

> **SOMA Flow** = **S**peaker-**O**wned **M**orphology & **A**coustic **Flow**

| 항목 | 내용 |
|---|---|
| **학교 / 학과** | 고려대학교 컴퓨터소프트웨어학과 |
| **학번** | 2026270546 |
| **이름** | 유정우 |

물리 발성 모델과 신경 음성 합성을 잇는 **해석 가능한 제어 인터페이스**에 대한 연구 코드입니다.
몸 벡터(258차원 음향 통계)로 화자의 바탕 음색을 정하고, **발성기관 상수 5개**(성도 길이 · H1−H2 · 음원 기울기 · 숨 섞임 · 비강)로 그 목소리를 조절합니다.
말하기, 악보 노래 합성(SVS), 노래 음색 변환(커버)을 하나의 flow 본체로 처리합니다.

> **공개 범위**: 코드 · 방법 · 집계된 실험 결과 · 예시 오디오를 공개합니다. **학습 데이터와 학습된 가중치는 공개하지 않습니다.**
> 기본 기준점(`center`)은 **학습 데이터 전체 평균 몸 벡터(`bnorm[0]`, 기본 음높이 약 233 Hz · 물리 엔진 성도 14.3 cm) + 발성기관 상수 `0σ` + 음역 고정 해제**입니다. 코드에 남아 있는 `soma` / `소마`는 예전 연구에서 쓴 여성 40명 평균 기반 프리셋(성도 11.5 cm · 340 Hz)을 가리킵니다.

## 예시 오디오 (Samples)

SOMA Flow로 생성한 **노래 커버**, **말하기 합성**, **발성기관 상수 개입** 샘플입니다. 모든 음성은 44.1 kHz로 생성되었으며, 말하기·발성기관 개입 샘플은 후처리 없는 모델 출력입니다. GitHub 재생을 위해 검은 화면 영상(mp4)으로 감쌌습니다.

> **참고**: 아래에 삽입된 GitHub 첨부 영상은 이전 `soma` 프리셋(성도 11.5 cm · 340 Hz) 기준으로 업로드된 예시이며, 아래 **주요 결과**와 [docs/results.md](docs/results.md)의 최신 수치는 **중앙 기준(`center`: 학습 평균 몸 벡터 · 상수 `0σ` · 음역 고정 해제)** 으로 통일해 재측정한 값입니다.

### 1. 노래 커버 — 칵테일 사랑 (Cocktail Love)

유튜버 꽃감이의 커버 영상에서 분리한 보컬의 음높이(RMVPE)와 발음 특징(Whisper)을 SOMA Flow 노래 입구 및 공유 MelFlow 본체로 변환한 결과입니다.

<details open>
<summary><b>반주 포함 완성본 (Stereo)</b></summary>

https://github.com/user-attachments/assets/392500d5-8790-4ed3-9db1-3939e5d9b6f9

</details>

<details>
<summary><b>보컬 단독 (Mono — 음색·발음 확인용)</b></summary>

https://github.com/user-attachments/assets/060f325c-9820-4554-a65b-318b22af3e43

</details>

> **저작권 안내**: 위 커버 음원은 연구 결과 시연 목적의 비상업적 예시이며, 원곡과 입력으로 사용한 꽃감이 커버 영상의 권리는 각 권리자에게 있습니다.

### 2. 말하기 합성

기준 음성(`soma`)의 258차원 몸 벡터와 기본 발성기관 조건으로 합성한 일상 대화 및 어려운 발음(잰말놀이·복합 받침) 예시입니다.

<details>
<summary><b>일상 대화 (4문장)</b></summary>

**01. "오늘 날씨가 정말 맑아서 산책하기 딱 좋은 것 같아요."**

https://github.com/user-attachments/assets/cacda1ac-93ad-485b-9d12-c23e421cf93f

**02. "어제 본 영화가 생각보다 훨씬 재미있어서 한 번 더 보고 싶어요."**

https://github.com/user-attachments/assets/c4bf2ba9-43eb-4bf8-bce1-62e417e59e22

**03. "고양이가 창문 앞에 앉아서 하루 종일 밖을 구경하고 있어요."**

https://github.com/user-attachments/assets/2a9d1c06-0473-46c6-9ab8-ad3cfc3369cb

**04. "천천히 해도 괜찮으니까 너무 걱정하지 마세요."**

https://github.com/user-attachments/assets/19288ca2-6141-480d-869a-02ce07477465

</details>

<details>
<summary><b>어려운 발음 · 잰말놀이 (3문장)</b></summary>

**05. "간장 공장 공장장은 강 공장장이고 된장 공장 공장장은 장 공장장이에요."**

https://github.com/user-attachments/assets/9e951317-704b-496d-84e5-b16ee32f43c0

**06. "경찰청 철창살은 외철창살이고 검찰청 철창살은 쌍철창살이에요."**

https://github.com/user-attachments/assets/4707b7cf-2183-4ebd-93cc-95eb9c2240bc

**07. "닭볶음탕에 넓적한 당면을 넣었더니 국물이 걸쭉하게 졸아들었어요."**

https://github.com/user-attachments/assets/da3a6b91-a71f-4f2e-a9db-3189afd34d7a

</details>

### 3. 발성기관 상수 개입 비교

몸 벡터와 시드를 고정한 상태에서 같은 문장(**"안녕하세요. 해당 프로젝트의 이름은 SOMA Flow입니다."**)에 대해 발성기관 상수 **1개만 ±2σ** 변경해 합성한 비교 샘플입니다.

<details>
<summary><b>기준점 및 5가지 개입 비교 (6개)</b></summary>

**00. 기준점 (δ = 0)**

https://github.com/user-attachments/assets/05761be7-0ce4-4b8f-943c-e5f30fbd94c0

**01. 성도 길이 (vtl) −2σ** — 공명관을 짧게

https://github.com/user-attachments/assets/bb8f1113-112d-4d5b-872a-c1d240cfc39a

**02. 성도 길이 (vtl) +2σ** — 공명관을 길게

https://github.com/user-attachments/assets/4ae28c3b-237f-4483-bab5-0720407e0436

**03. 음원 기울기 (tilt) +2σ** — 고역 에너지 증가(밝게)

https://github.com/user-attachments/assets/5ef82545-2e0c-4e50-9a0a-cf96d90a1989

**04. 숨 섞임 (aper) +2σ** — 비주기 기식 증가

https://github.com/user-attachments/assets/3111fe9f-7e5b-4153-b84b-14a070146df1

**05. 비강 지표 (nasal) +2σ** — 250 Hz 부근 저역이 450–900 Hz 대역보다 커지는 방향(실제 연구개 열림을 뜻하지는 않음)

https://github.com/user-attachments/assets/ccb94b74-8704-4439-82d1-a53223565686

</details>

## 구조

```
입력: 텍스트(IPA+조음 특징) · 악보 · 몸 벡터(258) · 발성기관 상수(5) · 원곡 보컬(커버)
  │
  ├─ Speaker (models/speaker.py)           인코더 → 운율 단계[발성기관 입구·음표 입구] → 디코더
  ├─ flow 디코더 (models/unified_flow.py)  PitchFlow + MelFlow 본체(말하기·노래 공유) + 노래 입구
  └─ BigVGAN 보코더 (models/vocoder.py)    44.1kHz, 사전학습 가중치를 이어 학습
물리 발성 엔진(physics/engine.py)은 소리를 출력에 섞지 않습니다. 기본 설정(평균 몸: 성도 14.3 cm · 233 Hz)과의 차이를 계산해, 말하기에는 몸 벡터 차이와 보정된 발성기관 상수를, 노래 커버에는 발성기관 상수만 중앙 기준(0σ)에 더해 넘깁니다.
```

자세한 설명: [docs/architecture.md](docs/architecture.md)

## 폴더

| 폴더 | 내용 |
|---|---|
| `soma_flow/articulatory/` | 발성기관 지표 추출(멜·F0 → 프레임별 10채널), 물리 엔진 보정, 지표 묶음 저장 |
| `soma_flow/models/` | Speaker, flow 디코더, 노래 입구, 보코더, 발음 심판(CTC), 보조 모듈 |
| `soma_flow/text/` | 한국어·다국어 텍스트 → IPA·조음 특징 |
| `soma_flow/physics/` | Kelly-Lochbaum 성도 + 비강 + 성문 공기역학 물리 엔진 |
| `soma_flow/data/` | 오디오·몸 벡터 핵심 규격(`audio_spec`), 보컬 분리·구절 분할 유틸(`audio_utils`), 배음 선명화·비언어 처리 (코퍼스별 수집·전처리 스크립트 제외) |
| `soma_flow/training/` | S1 Speaker · S2 flow · S3 flow+보코더 학습 및 공통 학습 유틸 |
| `soma_flow/synthesis/` | 추론, 악보 합성, 노래 커버 |
| `soma_flow/evaluation/` | UTMOS·CER 판정, 인과 개입 시험, 벤치마크, 커버 평가 |
| `soma_flow/pipeline/` | S0b~S7 학습·평가 체인 |
| `soma_flow/export/` | safetensors 묶기 |
| `docs/` | 구조, 데이터 카드, 결과, 알려진 한계 |

## 재현성 안내

이 저장소의 코드만으로는 연구 결과를 처음부터 재현할 수 없습니다.
- 연구 학습은 **이전 세대 체크포인트에서 이어 학습**했습니다. S1 Speaker는 이전 세대 말하기 모델에서, S2 flow의 공유 본체·노래 입구는 이전 세대 통합 flow에서 시작했고, 멜·몸 정규화 값도 이전 세대 체크포인트에서 읽습니다(`training/train_speaker.py`의 `norm_source`).
- 이전 세대 가중치와 S2 시작점 이식 스크립트는 공개하지 않았습니다. 따라서 `run_v8.py`를 그대로 실행하면 S1은 정규화 값을 찾지 못해 멈추고, S2는 연구와 다른 출발점에서 학습됩니다.
- 학습 데이터와 학습된 가중치도 공개하지 않습니다. 이 저장소는 **방법과 구현을 검토하기 위한 공개본**입니다.

## 실행 위치 설정

데이터·가중치가 없으므로 경로는 환경변수로 지정합니다(`soma_flow/paths.py`).

| 변수 | 기본값 | 내용 |
|---|---|---|
| `SOMA_DATA_ROOT` | `./data` | 전처리된 멜·F0·발성기관 지표 |
| `SOMA_CKPT_DIR` | `./checkpoints` | 체크포인트 (공개하지 않음) |
| `SOMA_RUNS_DIR` | `./runs` | 로그·평가 결과 |
| `SOMA_EXT_ROOT` | `./external` | RMVPE, 보컬 분리기, HuBERT 등 외부 도구 |

```bash
pip install -r requirements.txt
python -m soma_flow.articulatory.features extract --workers 8   # 발성기관 지표 추출
python -m soma_flow.articulatory.features stats
python -m soma_flow.pipeline.run_v8                              # S0b → S7
python -m soma_flow.evaluation.causal_intervention --gen v8      # 인과 개입 시험
```

## 주요 결과 (SOMA Flow, 중앙 기준)

| 항목 | 결과 |
|---|---|
| 발성기관 지표 추출 정확도 (원본 STFT 대비 r) | **0.87 ~ 0.99** |
| 말하기 벤치마크 (44.1 kHz, 중앙 기준) | CER **3.0%**, UTMOS **3.30**, 말투 간 일관성 **0.812**, 짧은 문장 실패 **0건** |
| 노래 커버 (칵테일 사랑 · 중앙 기준 · 시험곡 제외 ECAPA) | 입력 보컬 음색 뒤집힘 **21 / 98** (자기 음색 유지 77 / 98), 음정 오차 **0.09반음**, 옥타브 오류 **0.00%**, CER **28.4%**, UTMOS **2.38** |
| 타 모델 비교 (KSS 44.1 kHz 참조, 18문장) | UTMOS **3.72 / 3.64**, 어려운 CER **3.5%**, 일관성 **0.795**, 참조 유사도 **0.454** ([docs/results.md](docs/results.md) 5절) |
| 생성 속도 (RTF, RTX 5070 Ti) | **0.12 ~ 0.13** (타 모델 비교 조건 평균 0.13, 실시간 대비 약 7.5~8.2배 빠름 · 말하기 벤치마크 문장 세트 기준 0.25) |
| 비복제 검증 (한국어 스튜디오 학습 화자 321명·전원 여성, 경계 0.731) | 중앙 기준 최대 유사도 **0.706**, 경계 초과 **0명** ([docs/results.md](docs/results.md) 6절) |
| 악보 노래 합성 (SVS) | 동작하지만 실사용 품질 미달 ([docs/limitations.md](docs/limitations.md)) |
| 인과 개입 (5채널, 문장 10개 × 시드 5개 · 문장 단위 ±2σ) | 전 채널 단조성 **ρ = 1.00** · **음원 기울기(0.433)** 전 기준 통과 · 성도 길이 **0.322** (제어력·직교성 통과, 시드 간 흔들림 있음) · 비강(0.282)·성대(0.150)·숨 섞임(0.225)은 제어력 미달 |

전체 표와 타 로컬 모델 비교·측정 조건: [docs/results.md](docs/results.md)
한계와 다음 과제: [docs/limitations.md](docs/limitations.md)
다음 단계 학습 데이터 후보: [docs/dataset_candidates.md](docs/dataset_candidates.md)

## 한계 (요약)

- 발성기관 값은 실제 기관 관측이 아니라 **소리에서 계산한 원천-필터 음향 지표**입니다. 이 시스템은 발성 구조를 시뮬레이션하지 않고, **구조를 조절 좌표로 사용**합니다.
- 발성기관 5채널 모두 방향은 맞지만(ρ = 1.00), 제어력 기준(0.3)을 넘은 것은 음원 기울기·성도 길이뿐이고 비강·성대 상태(H1−H2)·숨 섞임의 반응 폭은 아직 작습니다.
- **몸 벡터와 발성기관 상수가 서로 다른 몸을 가리키면 몸 벡터가 음색을 대부분 정합니다.** 기존 몸 벡터에 평균 상수를 넣어도 성도 길이는 11.74 cm(원래 11.51 cm)에 머물렀습니다. 두 입력을 엇갈린 조합으로 학습하지 않았기 때문이며, 상수는 몸 벡터가 허용하는 범위 안에서만 작동합니다([docs/limitations.md](docs/limitations.md)).
- 감정 조절은 아직 몸과 별도의 조건에 의존하며, 학습 데이터는 중복 포함 약 900시간(한국어 스튜디오 말하기 321명은 여성 화자만 포함)으로 규모와 음역대 분포가 부족합니다([docs/data_card.md](docs/data_card.md), [docs/limitations.md](docs/limitations.md)).
- 중앙 기준 음성은 한국어 스튜디오 학습 화자 321명(전원 여성) 중 판정 경계(0.731)를 넘은 화자가 0명이지만([docs/results.md](docs/results.md) 6절), 학습이 실제 화자 데이터로 이루어졌고 임의 녹음의 몸 벡터도 입력할 수 있으므로 **구조적으로 비복제를 보장하지는 않습니다.**

## 라이선스

MIT License — [LICENSE](LICENSE) 참고. 외부 구성 요소는 [THIRD_PARTY.md](THIRD_PARTY.md) 참고.
