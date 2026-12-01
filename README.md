# SOMA Flow V8 — 발성기관을 좌표로 삼은 음성 합성

물리 발성 모델과 신경 음성 합성을 잇는 **해석 가능한 제어 인터페이스**에 대한 연구 코드입니다.
몸 벡터(258차원 음향 통계)로 화자의 바탕 음색을 정하고, **발성기관 상수 5개**(성도 길이 · H1−H2 · 음원 기울기 · 숨 섞임 · 비강)로 그 목소리를 조절합니다.
말하기, 악보 노래 합성(SVS), 노래 음색 변환(커버)을 하나의 flow 본체로 처리합니다.

> **공개 범위**: 코드 · 방법 · 집계된 실험 결과만 공개합니다. **학습 데이터와 학습된 가중치는 공개하지 않습니다.**
> 코드에 나오는 `soma` / `소마`는 연구에서 쓴 기준 음성(한 점의 몸 벡터·발성기관 프리셋)을 가리키는 이름입니다.

## 구조

```
입력: 텍스트(IPA+조음 특징) · 악보 · 몸 벡터(258) · 발성기관 상수(5) · 원곡 보컬(커버)
  │
  ├─ Speaker (models/speaker.py)           인코더 → 운율 단계[발성기관 입구·음표 입구] → 디코더
  ├─ flow 디코더 (models/unified_flow.py)  PitchFlow + MelFlow 본체(말하기·노래 공유) + 노래 입구
  └─ BigVGAN 보코더 (models/vocoder.py)    44.1kHz, 사전학습 가중치를 이어 학습
물리 발성 엔진(physics/engine.py)은 소리를 출력에 섞지 않고, 보정된 발성기관 값만 넘깁니다.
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
| `soma_flow/training/` | S1 Speaker · S2 flow · S3 flow+보코더 학습 (`legacy_*`는 의존용 이전 세대 코드) |
| `soma_flow/synthesis/` | 추론, 악보 합성, 노래 커버 |
| `soma_flow/evaluation/` | UTMOS·CER 판정, 인과 개입 시험, 벤치마크, 커버 판정 |
| `soma_flow/pipeline/` | S0~S8 학습·평가 체인 |
| `soma_flow/export/` | safetensors 묶기 |
| `docs/` | 구조, 데이터 카드, 결과, 알려진 한계 |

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
python -m soma_flow.pipeline.run_v8                              # S1 → S8
python -m soma_flow.evaluation.causal_intervention --gen v8      # 인과 개입 시험
```

## 주요 결과 (요약)

| 항목 | 결과 |
|---|---|
| 발성기관 지표 추출 정확도 (원본 STFT 대비 r) | 0.77 ~ 0.97 |
| 말하기 벤치마크 (v6b → v7 → V8) | CER 12.7% → 8.7% → **4.3%**, UTMOS 2.73 → 3.08 → **3.21** |
| 노래 커버 (원곡 음색 뒤집힘 구간) | v6b 7/122, v7 39/122, **V8 8/122** |
| 인과 개입 (5채널) | 방향·단조성은 대부분 맞음, **제어력은 기준(0.3) 미달** (0.06~0.21) |

전체 표와 측정 조건: [docs/results.md](docs/results.md)
한계와 다음 과제: [docs/limitations.md](docs/limitations.md)

## 한계 (요약)

- 발성기관 값은 실제 기관 관측이 아니라 **소리에서 계산한 원천-필터 음향 지표**입니다. 이 시스템은 발성 구조를 시뮬레이션하지 않고, **구조를 조절 좌표로 사용**합니다.
- 발성기관 입력의 반응 폭은 아직 작습니다.
- 학습은 실제 화자 데이터로 이루어졌습니다. 기준 캐릭터는 화자 인식 기준으로 학습 화자 한 명과 구별되지 않는 결과가 나왔습니다(docs/results.md). **비복제를 보장하지 않습니다.**

## 라이선스

MIT License — [LICENSE](LICENSE) 참고. 외부 구성 요소는 [THIRD_PARTY.md](THIRD_PARTY.md) 참고.
