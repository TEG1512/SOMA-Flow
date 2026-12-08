# 외부 구성 요소

이 저장소에는 아래 구성 요소의 **코드나 가중치가 들어 있지 않습니다.** 각자의 라이선스에 따라 따로 받아야 합니다.

| 구성 요소 | 쓰는 곳 | 출처 |
|---|---|---|
| BigVGAN-v2 (44.1kHz, 128밴드) | 보코더, 판별기 | NVIDIA (`github.com/NVIDIA/BigVGAN`, Lee et al., ICLR 2023) |
| Whisper large-v3-turbo | CER 판정, 커버 발음 특징 | OpenAI (`openai/whisper-large-v3-turbo`, Radford et al., ICML 2023) |
| UTMOS (`utmos22_strong`, SpeechMOS v1.2.0) | 자동 음질 예측 | tarepan/SpeechMOS (Saeki et al., Interspeech 2022) |
| ECAPA-TDNN 화자 임베딩 | 화자 유사도 측정 | SpeechBrain (`speechbrain/spkrec-ecapa-voxceleb`) |
| HuBERT (`chinese-hubert-base`) | 의미 단위 보조 정답 | TencentGameMate (`github.com/TencentGameMate/chinese_speech_pretrain`) |
| RMVPE | 노래 음높이 추출 | RMVPE (코드 내 `Applio`, `github.com/IAHispano/Applio` 구현·가중치 연동) |
| MelBand Roformer | 고품질 보컬 분리·잔향 제거 | `audio-separator` 기반 MelBand Roformer / BS-Roformer 체크포인트 |
| Demucs (`htdemucs_ft`) | 보컬 분리 | Meta Research (Rouard et al., ICASSP 2023) |

> **배치 경로 안내**: 실행 시 BigVGAN 소스는 `third_party/BigVGAN`에, 로컬 외부 모델은 `SOMA_EXT_ROOT` 환경변수 경로(기본 `./external`, `soma_flow/paths.py` 참고)에 두고 사용합니다.

## 참고한 방법
- Kelly & Lochbaum (1962), Rosenberg (1971): 성도 관 모델, 성문 파형
- Pink Trombone (Neil Thapen): 물리 발성 엔진(`soma_flow/physics/vocal_tract.py`, `engine.py`)의 성도·비강 분절 관 구조(44/28 분절 비율, 17/44 연구개 분기, 비강 단면 프로파일) 구현에 참고 — 원 코드는 포함하지 않고 Python/Numba로 재작성했으며 공기역학(폐·입안 압력, 소스-성도 상호작용)과 한국어 조음 동작을 추가
- Guenther et al. (2006): DIVA
- Ren et al. (2021) FastSpeech 2 · Kim et al. (2020) Glow-TTS (MAS 정렬)
- Lipman et al. (2023) Flow Matching · Mehta et al. (2024) Matcha-TTS · Peebles & Xie (2023) DiT(AdaLN)
- Lee et al. (2023) BigVGAN · Morise et al. (2016) WORLD
- Wang, Takaki, Yamagishi (2019) Neural Source-Filter, arXiv:1904.12088
- Engel, Hantrakul, Gu, Roberts (2020) DDSP, ICLR

## 학습 데이터
학습 데이터는 공개하지 않습니다. 사용한 데이터의 종류는 [docs/data_card.md](docs/data_card.md)에 적었습니다. 각 데이터의 이용 약관은 원 제공처를 따릅니다.
