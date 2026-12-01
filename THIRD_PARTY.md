# 외부 구성 요소

이 저장소에는 아래 구성 요소의 **코드나 가중치가 들어 있지 않습니다.** 각자의 라이선스에 따라 따로 받아야 합니다.

| 구성 요소 | 쓰는 곳 | 출처 |
|---|---|---|
| BigVGAN-v2 (44.1kHz, 128밴드) | 보코더, 판별기 | NVIDIA, `github.com/NVIDIA/BigVGAN` → `third_party/BigVGAN` |
| Whisper large-v3-turbo | CER 판정, 커버 발음 특징 | OpenAI |
| UTMOS (`utmos22_strong`, SpeechMOS v1.2.0) | 자동 음질 예측 | tarepan/SpeechMOS |
| ECAPA 화자 임베딩 | 화자 유사도 측정 | SpeechBrain |
| HuBERT (chinese-hubert-base) | 의미 단위 보조 정답 | → `$SOMA_EXT_ROOT` |
| RMVPE | 노래 음높이 추출 | → `$SOMA_EXT_ROOT` |
| MelBand Roformer, Demucs | 보컬 분리 | → `$SOMA_EXT_ROOT` |

## 참고한 방법
- Kelly & Lochbaum (1962), Rosenberg (1971): 성도 관 모델, 성문 파형
- Guenther et al. (2006): DIVA
- Ren et al. (2021) FastSpeech 2 · Kim et al. (2020) Glow-TTS (MAS 정렬)
- Lipman et al. (2023) Flow Matching · Mehta et al. (2024) Matcha-TTS · Peebles & Xie (2023) DiT(AdaLN)
- Lee et al. (2023) BigVGAN · Morise et al. (2016) WORLD
- Wang, Takaki, Yamagishi (2019) Neural Source-Filter, arXiv:1904.12088
- Engel, Hantrakul, Gu, Roberts (2020) DDSP, ICLR

## 학습 데이터
학습 데이터는 공개하지 않습니다. 사용한 데이터의 종류는 [docs/data_card.md](docs/data_card.md)에 적었습니다. 각 데이터의 이용 약관은 원 제공처를 따릅니다.
