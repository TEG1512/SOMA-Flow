# 다음 단계 학습 데이터 후보 (2026-12-01 확인)

규모 확장(목표 약 5만 시간)을 위해 검토 중인 **공개·구매 가능 데이터셋 후보**입니다. 이 연구에서 이미 학습에 쓴 데이터 목록은 아닙니다.
시간·라이선스·녹음 환경은 논문·공식 페이지·데이터 카드를 웹 검색으로 확인한 값입니다. **(미확인)** 표시는 검색으로 확인하지 못한 값이며, 받기 전에 공식 라이선스 원문을 다시 확인해야 합니다.

## 품질 등급
| 등급 | 기준 | 쓰는 곳 |
|---|---|---|
| **A** | 스튜디오·무향실·조용한 방 녹음, 44.1 kHz 이상 | 모든 단계. 음색(MelFlow)·보코더 학습의 주재료 |
| **B** | 정제·선별된 대규모 데이터, 또는 녹음 상태가 사람마다 다른 데이터 | 거른 뒤 말하기 모델·일부 음색 학습 |
| **C** | 실제 환경 녹음(유튜브·방송·인터뷰·크라우드소싱), 배경음·저대역 섞임 | 말하는 법(발음·운율)만. 음색·보코더 학습에는 쓰지 않음 |

## 1. 말하기
| 데이터 | 품질 | 언어 | 규모 | 녹음 | 라이선스 | 비고 |
|---|---|---|---|---|---|---|
| [KSS](https://huggingface.co/datasets/Bingsu/KSS_Dataset) | A | ko | 약 12시간, 1명 | 전문 성우, 44.1 kHz | CC BY-NC-SA 4.0 | |
| [DataoceanAI 한국어 다화자 합성 코퍼스](https://dataoceanai.com/datasets/tts/korea-korean-multi-speaker-speech-synthesis-corpus/) | A | ko | 26.84시간, 29명 | 전문 스튜디오, 48 kHz 24-bit | **유료** | 공개 데이터 중 한국어 스튜디오 다화자는 찾지 못함 |
| [Hi-Fi TTS](https://www.openslr.org/109/) | A | en | 약 291.6시간, 10명 | 44.1 kHz (96 kHz 녹음 후 변환) | CC BY 4.0 | LibriVox 기반, 화자당 16~53시간 |
| [DailyTalk](https://github.com/keonlee9420/dailytalk) | A | en | 약 20시간, 대화 2,541개 | 44.1 kHz | CC BY-SA 4.0 (저자는 학술용으로 안내) | 대화체 |
| [CSMSC (Data Baker)](https://arxiv.org/pdf/2010.09275v3) | A | zh | 12시간, 1명 | 48 kHz | (미확인) | |
| [HiFiTTS-2](https://www.isca-archive.org/interspeech_2025/langman25_interspeech.html) 44.1 kHz | B | en | 약 31,700시간 | LibriVox 오디오북, 대역폭으로 선별 | CC BY 4.0 (2차 자료) | 일반인 낭독이라 녹음 상태 편차 |
| [LibriTTS-R](https://openslr.org/141/) | B | en | 585시간, 2,456명 | 복원 처리, **24 kHz** | CC BY 4.0 | 대역폭이 낮아 음색 학습엔 부적합 |
| [CoreaSpeech](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5b221bc040a287a255a0f311598aec61-Abstract-Datasets_and_Benchmarks_Track.html) | B | ko | 700시간, 21,449명 | 공개 한국어 데이터 2,058시간에서 선별 | CC BY-NC 4.0 | 다른 한국어 후보와 겹칠 수 있음 |
| [Zeroth-Korean](https://www.openslr.org/40) | B | ko | 51.6시간, 105명 | 낭독 (음성 인식용) | CC BY 4.0 | |
| [WenetSpeech4TTS](https://huggingface.co/datasets/Wenetspeech4TTS/WenetSpeech4TTS) | B | zh | 12,800시간 | WenetSpeech(실제 환경) 정제, 품질 등급별 | CC BY 4.0 + 비상업 문구 | Premium 945 · Standard 4,056 · Basic 7,226시간. Premium 위주 권장 |
| [Emilia-YODAS](https://huggingface.co/datasets/amphion/Emilia-Dataset) 한국어 | C | ko | 약 7,300시간 | 유튜브, 자동 정제 | CC BY 4.0 (YODAS 부분) | 원본 Emilia 한국어(약 200시간)는 CC BY-NC 4.0 |
| [ReazonSpeech](https://huggingface.co/datasets/reazon-research/reazonspeech) | C | ja | 약 35,000시간 | 지상파 방송 | CDLA-Sharing-1.0 + 저작권법 30조의4 목적 한정 | 음성 인식용 |
| [AIHub 한국인 대화음성](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=130) | C | ko | 일상 대화 2,000 + 방송 2,000시간 | 대화·방송 | AIHub 약관 | 시간은 소개 페이지 기준 |
| [AIHub 한국어 강의 음성](https://github.com/knlee-voice/AI.Tech/blob/master/docs/KoSpeechDB.md) | C | ko | 4,000시간 이상 | EBS·온라인 강의 | AIHub 약관 | 시간은 2차 정리 문서 기준 |

## 2. 노래
| 데이터 | 품질 | 언어 | 규모 | 녹음 | 라이선스 | 비고 |
|---|---|---|---|---|---|---|
| [GTSinger](https://huggingface.co/datasets/YGGYY/GTSinger) | A | 9개 언어 | 노래 80.59 + 말하기 16.16시간 | 전문 스튜디오 | CC BY-NC-SA 4.0 | **악보(MusicXML)** |
| [M4Singer](https://neurips.cc/virtual/2022/poster/55688) | A | zh | 29.77시간, 20명 | 무반주 녹음 | CC BY-NC-SA 4.0 (논문) | 악보. HF 미러는 MIT 표기 → 공식 확인 필요 |
| Opencpop | A | zh | 5.25시간 | (미확인) | CC BY-NC-ND 4.0 (2차 자료) | MIDI. 팀 허가 필요 |
| [CSD](https://zenodo.org/record/4916302) | A | ko, en | 100곡 (한국어 50곡 약 2시간) | 전문 가수 1명 | CC BY-NC-SA 4.0 | MIDI |
| [Tohoku Kiritan](https://www.jstage.jst.go.jp/article/ast/42/3/42_E2074/_article) | A | ja | 50곡, 약 57분 | 스튜디오 | 연구 한정 (비교표 기준) | MusicXML |
| [PJS](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus) | A | ja | 노래 100곡 + 낭독 100문장 (총 시간 미표기) | 조용한 방, 48 kHz | CC BY-SA 4.0 (상업 가능) | MIDI·MusicXML |
| [PopCS](https://raw.githubusercontent.com/MoonInTheRiver/DiffSinger/master/docs/README-SVS-popcs.md) | A | zh | 117곡, 약 5.89시간 | (미확인) | CC BY-NC-SA 4.0 | 기관 메일 신청 |
| [NHSS](https://hltnus.github.io/NHSSDatabase) | A | en | 100곡, 약 7시간 | (미확인) | (미확인) | 노래·말하기 짝 |
| [SingStyle111](https://dsqvival.github.io/singstyle111) | A | 다국어 | 111곡, 약 12.8시간, 8명 | 스튜디오 | 연구 무료, 상업 금지 | 같은 곡 여러 창법 |
| [SingNet](https://arxiv.org/html/2505.09325) 샘플팩 | B | 다국어 | 321시간 | 전문 가수 보컬 소스 | (미확인) | 분리 보컬 부분(2,629시간)은 제외 |
| [Sonovox](https://sonovox.ai/) | A | (미확인) | 25,000분 이상 | 무처리 스튜디오 보컬 | **유료** (영구 사용권 광고) | 업체 홍보 기준, 악보 포함 여부 미확인 |
| [SoulX-Singer](https://arxiv.org/html/2602.07803) 학습 데이터 | — | zh, en, yue | 약 42,000시간 | — | **공개 확인 안 됨** | 합계에서 제외 |

## 3. 목소리 상태 · 감정 · 비언어
| 데이터 | 품질 | 언어 | 규모 | 녹음 | 라이선스 | 비고 |
|---|---|---|---|---|---|---|
| [EARS](https://sp-uhh.github.io/ears_dataset/) | A | en | 약 100시간, 107명 | 무향실, 48 kHz | CC BY-NC 4.0 | 낭독 스타일 7종·감정 22종 |
| [Expresso](https://speechbot.github.io/expresso) | A | en | 약 41시간, 4명 | (미확인) | CC BY-NC 4.0 | 말투 34종 |
| [JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) | A | ja | 3.94시간, 4명 | (미확인) | (미확인) | 감정 6종 + 비언어 |
| [SMIIP-NV](https://axunyii.github.io/SMIIP-NV) | A | zh | 약 33시간, 37명 | (미확인) | CC BY-NC 4.0 (HF는 NC-SA) | |
| [ESD](https://arxiv.org/abs/2105.14762) | B | en, zh | 29시간, 20명 | (미확인, 16 kHz로 알려짐) | (미확인) | 감정 5종. 대역폭 확인 전까지 B |
| [NonVerbalSpeech-38K](https://nonverbalspeech38k.github.io/nonverspeech38k) | C | 다국어 | 약 131시간 | 실제 매체 | (미확인) | 비언어 10종 |
| [NonverbalTTS](https://arxiv.org/abs/2507.13155) | C | en | 약 17시간 | VoxCeleb(인터뷰) 위주 + Expresso | Apache 2.0 (2차 자료) | 원본 라이선스 별도 |
| [VocalSound](https://sls.csail.mit.edu/downloads/vocalsound) | C | — | 21,024녹음, 3,365명 | 크라우드소싱 | CC BY-SA 4.0 | 웃음·한숨·기침 등 |

## 4. 합계 (확인된 시간 기준)
| 품질 | 시간 | 주요 구성 |
|---|---|---|
| **A** | **약 710시간** | Hi-Fi TTS 292 · EARS 100 · GTSinger 81 · Expresso 41 · SMIIP-NV 33 · M4Singer 30 · 그 밖의 스튜디오 데이터 |
| B | 약 46,200시간 | HiFiTTS-2 31,700 · WenetSpeech4TTS 12,800 · CoreaSpeech 700 · LibriTTS-R 585 · SingNet 321 · ESD 29 · Zeroth 52 |
| C | 약 50,450시간 | ReazonSpeech 35,000 · Emilia-YODAS 7,300 · AIHub 대화·강의 약 8,000 · 비언어 148 |
| **전체** | **약 97,000시간** | |

- **A 등급은 전체의 1% 미만**입니다. 스튜디오 품질 데이터는 대부분 수십 시간 규모입니다.
- 한국어는 A가 KSS(12시간)와 유료 DataoceanAI(27시간)뿐이고, 대부분 B·C입니다. 한국어 A 등급을 늘리려면 **AIHub 014 같은 스튜디오 녹음 TTS 데이터를 더 찾거나 직접 녹음을 의뢰**해야 합니다.
- 악보가 있는 노래는 PJS를 빼면 모두 비상업 또는 연구 한정입니다.

## 5. 학습 단계별 데이터 사용 계획
원칙: **발음·운율은 많은 데이터에서, 음색·음질은 좋은 데이터에서** 배웁니다. 품질이 낮은 데이터가 음색 학습에 섞이면 결과 음성이 먹먹해지거나 잡음이 섞입니다.

| 단계 | 배우는 것 | 쓰는 데이터 | 거르기 기준 |
|---|---|---|---|
| 발성기관 지표 추출 (S0) | 프레임별 기관 지표 | 모든 데이터 | 추출 실패·무성 클립 제외 |
| S1 말하는 법 (Speaker) | 발음·길이·음높이·세기·발성기관 축 | **A + B + C** (C는 뽑힘 가중치 낮게) | CER ≤ 기준, 겹친 말·음악 구간 제외. 한국어 뽑힘 비율 30~40% |
| S1 목소리 상태 입력 | 감정·말투·비언어 | 3절 데이터 전체 (C는 라벨 용도) | 라벨 신뢰도 |
| S2 MelFlow (음색) | 세밀한 멜·음색 | **A + 거른 B만**, C 제외 | 원 샘플레이트 44.1 kHz 이상, 실측 대역폭 16 kHz 이상, UTMOS·SNR 기준. LibriTTS-R(24 kHz)·ESD는 제외 |
| S2 노래 입구 (커버) | 노래 음색 | 2절 A + SingNet 샘플팩 | 분리 보컬 제외, 반주 없는 녹음만 |
| S1·S2 악보 합성 (SVS) | 음표 → 음높이·길이 | 악보 있는 노래: GTSinger · M4Singer · Opencpop · CSD · Kiritan · PJS · AIHub 가창 004(MIDI) | 음표-음성 정렬 품질 점수 |
| S3 보코더 이어 학습 | 파형 질감 | **A만** | 원 샘플레이트 44.1 kHz 이상 |
| 평가 (벤치마크·인과 개입) | — | A 등급 일부를 학습에서 빼서 보관 | 화자 겹침 없게 |

- 기반 학습 → 한국어 비중을 높인 이어 학습의 두 단계로 진행하면, 한국어 비율이 낮은 대규모 데이터로도 한국어 품질을 지킬 수 있습니다.
- C 등급을 쓰는 양은 S2 이후로 넘어가지 않게, 데이터 장부에 등급을 기록해 단계별 로더가 걸러 쓰도록 합니다.
