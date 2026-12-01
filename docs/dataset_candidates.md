# 다음 단계 학습 데이터 후보 (2026-12-01 확인)

규모 확장(목표 약 5만 시간)을 위해 검토 중인 **공개 데이터셋 후보**입니다. 이 연구에서 이미 학습에 쓴 데이터 목록은 아닙니다.
시간·라이선스는 각 데이터셋의 논문·공식 페이지·데이터 카드를 웹 검색으로 확인한 값입니다(2026-12-01). **실제로 받기 전에는 공식 라이선스 원문을 다시 확인해야 합니다.** 출처끼리 다른 경우는 표에 함께 적었습니다.

## 1. 말하기

| 데이터 | 언어 | 규모 | 라이선스 | 비고 |
|---|---|---|---|---|
| [Emilia-YODAS](https://huggingface.co/datasets/amphion/Emilia-Dataset) 한국어 | ko | 약 7,300시간 | CC BY 4.0 (YODAS 부분) | 원본 Emilia 한국어(약 200시간)는 CC BY-NC 4.0. 접근 시 약관 동의 |
| [CoreaSpeech](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5b221bc040a287a255a0f311598aec61-Abstract-Datasets_and_Benchmarks_Track.html) | ko | 700시간, 화자 21,449명 | CC BY-NC 4.0 | 공개 한국어 데이터 2,058시간에서 고른 부분집합 → **다른 한국어 후보와 겹칠 수 있음** |
| [KSS](https://huggingface.co/datasets/Bingsu/KSS_Dataset) | ko | 약 12시간 (12,853문장, 1명) | CC BY-NC-SA 4.0 | 미러 기준, 원 배포처 확인 필요 |
| [HiFiTTS-2](https://www.isca-archive.org/interspeech_2025/langman25_interspeech.html) 44.1 kHz | en | 약 31,700시간 | CC BY 4.0 (2차 자료 기준) | LibriVox 오디오북. 22.05 kHz 판은 약 36,700시간 |
| [LibriTTS-R](https://openslr.org/141/) | en | 585시간, 화자 2,456명 | CC BY 4.0 | 24 kHz |
| [WenetSpeech4TTS](https://huggingface.co/datasets/Wenetspeech4TTS/WenetSpeech4TTS) | zh | 12,800시간 | CC BY 4.0, 단 데이터 카드에 "비상업 목적" 문구 | 품질별 부분집합 Premium 945 · Standard 4,056 · Basic 7,226시간 |
| [ReazonSpeech](https://huggingface.co/datasets/reazon-research/reazonspeech) | ja | 약 35,000시간 | CDLA-Sharing-1.0 + 일본 저작권법 30조의4 목적 한정 | 지상파 방송 음성 |

## 2. 노래

| 데이터 | 언어 | 규모 | 라이선스 | 비고 |
|---|---|---|---|---|
| [GTSinger](https://huggingface.co/datasets/YGGYY/GTSinger) | 9개 언어 | 노래 80.59시간 + 말하기 16.16시간 | CC BY-NC-SA 4.0 | **악보(MusicXML) 포함 → SVS 핵심 재료** |
| [M4Singer](https://neurips.cc/virtual/2022/poster/55688) | zh | 29.77시간, 가수 20명 | CC BY-NC-SA 4.0 (논문) | 악보 포함. HF 미러는 MIT로 표기돼 있어 공식 저장소 확인 필요 |
| Opencpop | zh | 5.25시간 | CC BY-NC-ND 4.0 (2차 자료) | MIDI 포함. 팀 허가 필요 |
| [CSD](https://zenodo.org/record/4916302) | ko, en | 100곡 (한국어 50곡 약 2시간, 전체 시간 미확인) | CC BY-NC-SA 4.0 | MIDI 포함 |
| [Tohoku Kiritan](https://www.jstage.jst.go.jp/article/ast/42/3/42_E2074/_article) | ja | 50곡, 약 57분 | 연구 목적 한정 (비교표 기준) | MusicXML 포함 |
| [PJS](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus) | ja | 노래 100곡 + 낭독 100문장 (총 시간 미표기, 압축 0.26 GB) | CC BY-SA 4.0 (상업 이용 가능) | MIDI·MusicXML 포함 |
| [PopCS](https://raw.githubusercontent.com/MoonInTheRiver/DiffSinger/master/docs/README-SVS-popcs.md) | zh | 117곡, 약 5.89시간 | CC BY-NC-SA 4.0 | 기관 메일로 신청 |
| [NHSS](https://hltnus.github.io/NHSSDatabase) | en | 100곡, 약 7시간 (노래·말하기 짝) | 미확인 | |
| [SingStyle111](https://dsqvival.github.io/singstyle111) | 다국어 | 111곡, 약 12.8시간 | 연구 목적 무료, 상업 이용 금지 (이용 서약서) | |
| [SingNet](https://arxiv.org/html/2505.09325) 샘플팩 부분 | 다국어 | 321시간 | 미확인 | 분리 보컬 부분(2,629시간)은 원칙상 제외 |
| [SoulX-Singer](https://arxiv.org/html/2602.07803) 학습 데이터 | zh, en, yue | 약 42,000시간 | **공개 확인 안 됨** | 모델·평가셋만 공개된 것으로 보임 → 합계에서 제외 |

## 3. 목소리 상태 · 감정 · 비언어

| 데이터 | 언어 | 규모 | 라이선스 | 비고 |
|---|---|---|---|---|
| [EARS](https://sp-uhh.github.io/ears_dataset/) | en | 약 100시간, 화자 107명 | CC BY-NC 4.0 | 48 kHz 무향실, 낭독 스타일 7종·감정 22종 |
| [NonVerbalSpeech-38K](https://nonverbalspeech38k.github.io/nonverspeech38k) | 다국어 | 38,718샘플, 약 131시간 | 미확인 | 비언어 10종 |
| [SMIIP-NV](https://axunyii.github.io/SMIIP-NV) | zh | 약 33시간, 화자 37명 | CC BY-NC 4.0 (HF 카드는 CC BY-NC-SA 4.0) | 감정 5종 · 비언어 3종 |
| [NonverbalTTS](https://arxiv.org/abs/2507.13155) | en | 약 17시간 | Apache 2.0 (2차 자료 기준) | VoxCeleb·Expresso를 가공 → 원본 라이선스 별도 확인 |
| [Expresso](https://speechbot.github.io/expresso) | en | 약 41시간 (낭독 11 + 즉흥 30), 화자 4명 | CC BY-NC 4.0 | |
| [ESD](https://arxiv.org/abs/2105.14762) | en, zh | 29시간, 화자 20명 | 미확인 | 감정 5종 |
| [JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) | ja | 3.94시간, 화자 4명 | 미확인 | 감정 6종 + 비언어 |
| [VocalSound](https://sls.csail.mit.edu/downloads/vocalsound) | — | 21,024녹음, 3,365명 (총 시간 미표기) | CC BY-SA 4.0 | 웃음·한숨·기침 등 |

## 4. 합계

| 구분 | 확인된 시간 합 |
|---|---|
| 말하기 | 약 88,100시간 (ReazonSpeech 35,000 · HiFiTTS-2 31,700 · WenetSpeech4TTS 12,800 · 한국어 약 8,000 등) |
| 노래 | 약 465시간 (SoulX-Singer 제외) |
| 상태·감정·비언어 | 약 355시간 |
| **전체** | **약 88,900시간** |

**한국어 비중 원칙을 적용하면**
- 확인된 한국어 후보는 Emilia-YODAS 약 7,300 + CoreaSpeech 700 + KSS 12 ≈ **약 8,000시간**입니다. CoreaSpeech가 다른 공개 한국어 데이터에서 골라 만든 것이라 실제로는 이보다 적을 수 있습니다.
- 한국어를 전체의 40% 이상으로 유지하면 전체 규모는 **약 2만 시간**이 상한입니다. 나머지 다른 언어 데이터는 대부분 일부만 뽑아 쓰게 됩니다.
- 5만 시간을 채우려면 한국어 비율 기준을 낮추거나(예: 15~20%), 한국어 대규모 데이터를 더 확보해야 합니다.

**라이선스 분포**
- 상업 이용이 가능한 것으로 표기된 데이터: Emilia-YODAS, HiFiTTS-2, LibriTTS-R, PJS, VocalSound, (NonverbalTTS는 원본 확인 필요)
- 악보가 있는 노래 데이터는 PJS를 빼면 모두 비상업 또는 연구 한정입니다.
