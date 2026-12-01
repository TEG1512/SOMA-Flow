# SOMA Flow V8 예시 오디오

SOMA Flow V8로 생성한 **말하기**, **발성기관 상수 개입(인과 시험)**, **노래 커버** 예시 오디오입니다. 모든 음성은 44.1 kHz로 생성되었으며, 별도 후처리 없이 모델 출력을 그대로 담았습니다.

## 1. 노래 커버 (`singing/`)

원곡 보컬에서 추출한 음높이(RMVPE)와 발음 특징(Whisper)을 SOMA Flow V8 노래 입구 및 공유 MelFlow 본체로 변환한 결과입니다.

| 파일 | 구성 | 설명 |
|---|---|---|
| [cocktail_love_cover.mp3](singing/cocktail_love_cover.mp3) | 반주 포함 완성본 (Stereo, 320 kbps) | **칵테일 사랑 (Cocktail Love)** — SOMA Flow V8 커버 |
| [cocktail_love_vocal.mp3](singing/cocktail_love_vocal.mp3) | 보컬 단독 (Mono, 192 kbps) | 반주 없이 합성된 보컬 음색과 발음만 확인하는 용도 |

> **저작권 안내**: 위 커버 음원은 연구 결과 시연 목적의 비상업적 예시입니다. 원곡의 저작권은 원저작권자에게 있습니다.

## 2. 말하기 합성 (`speech/`)

기준 음성(`soma`)의 258차원 몸 벡터와 기본 발성기관 조건으로 합성한 일상 문장 및 어려운 발음(잰말놀이·복합 받침) 예시입니다.

| 파일 | 문장 원문 | 구분 |
|---|---|---|
| [01_daily_weather.wav](speech/01_daily_weather.wav) | 오늘 날씨가 정말 맑아서 산책하기 딱 좋은 것 같아요. | 일상 대화 |
| [02_daily_movie.wav](speech/02_daily_movie.wav) | 어제 본 영화가 생각보다 훨씬 재미있어서 한 번 더 보고 싶어요. | 일상 대화 |
| [03_daily_cat.wav](speech/03_daily_cat.wav) | 고양이가 창문 앞에 앉아서 하루 종일 밖을 구경하고 있어요. | 일상 대화 |
| [04_daily_comfort.wav](speech/04_daily_comfort.wav) | 천천히 해도 괜찮으니까 너무 걱정하지 마세요. | 일상 대화 |
| [05_tongue_twister_1.wav](speech/05_tongue_twister_1.wav) | 간장 공장 공장장은 강 공장장이고 된장 공장 공장장은 장 공장장이에요. | 잰말놀이 |
| [06_tongue_twister_2.wav](speech/06_tongue_twister_2.wav) | 경찰청 철창살은 외철창살이고 검찰청 철창살은 쌍철창살이에요. | 잰말놀이 |
| [07_complex_cooking.wav](speech/07_complex_cooking.wav) | 닭볶음탕에 넓적한 당면을 넣었더니 국물이 걸쭉하게 졸아들었어요. | 복합 발음 |

## 3. 발성기관 상수 개입 비교 (`articulatory/`)

몸 벡터와 시드를 고정한 상태에서 **같은 문장("안녕하세요, 오늘도 같이 놀아요.")**에 대해 발성기관 상수 **1개만 ±2σ** 변경해 합성한 인과 개입 시험 샘플입니다.

| 파일 | 변경한 발성기관 상수 | 비고 |
|---|---|---|
| [00_baseline.wav](articulatory/00_baseline.wav) | 없음 (기준점, δ = 0) | 비교 기준 |
| [01_vtl_short_m2.wav](articulatory/01_vtl_short_m2.wav) | 성도 길이 (vtl) **−2σ** | 공명관을 짧게 |
| [02_vtl_long_p2.wav](articulatory/02_vtl_long_p2.wav) | 성도 길이 (vtl) **+2σ** | 공명관을 길게 |
| [03_tilt_bright_p2.wav](articulatory/03_tilt_bright_p2.wav) | 음원 기울기 (tilt) **+2σ** | 고역 에너지 증가(밝게) |
| [04_aper_breathy_p2.wav](articulatory/04_aper_breathy_p2.wav) | 숨 섞임 (aper) **+2σ** | 비주기 기식 증가 |
| [05_nasal_p2.wav](articulatory/05_nasal_p2.wav) | 비강 (nasal) **+2σ** | 콧소리 공명 증가 |
