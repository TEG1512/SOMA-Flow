"""곡 하나를 소마 목소리로 커버 (RVCCoverStudio 방식 참고).
  1) 보컬 분리: MelBand Roformer → 코러스·화음 제거(Karaoke) → 잔향 절반 제거 ($SOMA_EXT_ROOT/seedvc\sepenv). 없으면 Demucs.
     코러스·화음은 반주에 다시 섞어 원곡 화음 유지, 변환은 메인 보컬만.
  2) 음높이: RMVPE + 옥타브 튐 보정(soma_flow.synthesis.pitch_rmvpe). harvest 는 고음에서 옥타브를 자주 틀렸다.
  3) 키: 학습 데이터 음역(soma_flow.data.singing_hi_index)을 넘는 프레임 비율을 보고 고른다. 기본은 옥타브 단위만(반주 키 유지).
     --fit semitone: 반음 단위로 고르고 반주도 같이 옮긴다(음역 밖 고음이 많을 때).
  4) 구절마다 SingVC → 노래 보코더 → 원 보컬 음량에 맞춰 반주와 합치기.
사용: python -m soma_flow.synthesis.cover <곡 파일> [--ckpt singvc_v6c_latest.pt] [--dev cuda:1] [--key 0] [--fit octave|semitone] [--sep hq|demucs]
결과: <out>/soma_cover.wav(반주 포함) · soma_vocal.wav(소마 보컬만) · vocals.wav/accomp.wav(분리 결과)"""
import argparse
import os
from soma_flow.paths import COVERS_DIR, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import os
import shutil
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import os
SR = 44100


BLUR_RATES = (0.88, 0.94, 1.0, 1.06, 1.13, 0.91, 1.10)


def blur_content(C, s16, dev, n=5, center=1.0):
    """발음 특징을 뽑기 전에 원곡 보컬을 r 배 빠르기로 재생한 것처럼(공명·음높이 r 배) 바꾼 여러 버전에서 특징을 뽑아 평균.
    발음 내용은 버전마다 같고 원곡 가수 고유의 공명 결만 버전마다 달라져서, 평균을 내면 그 결이 흐려진다.
    학습 데이터 만들 때 쓰던 흔들기(0.88~1.14)와 같은 범위라 모델이 처음 보는 입력이 아니다."""
    if n <= 1:
        return C.encode([C.perturb(s16, center)], dev, [center])[0]
    rs = [r * center for r in BLUR_RATES[:n]]
    feats = C.encode([C.perturb(s16, r) for r in rs], dev, rs)
    T = min(len(f) for f in feats)
    return np.mean([f[:T].astype(np.float32) for f in feats], 0).astype(np.float16)


def repair_lead(sd, voc_dry, win=0.5, lead_ratio=0.7, corr_min=0.85, side_db=-15.0):
    """Karaoke 모델은 '앞에 나온 한 목소리'만 메인으로 남긴다 → 같은 가수가 겹쳐 부른(더블링) 곳에서는 가운데 메인 보컬을
    코러스로 반쯤 보내 버렸다(SzszEDwLL2c 2:57~3:00: 메인으로 간 비율 38%). 진짜 코러스는 좌우로 넓게 깔려 있다.
    → 0.5초 창마다 [보컬 중 메인으로 간 비율 < lead_ratio] 이고 [코러스가 가운데(좌우 상관 ≥ corr_min, 측면/중앙 ≤ side_db)] 이면
      잘못 나뉜 것으로 보고 그 창은 보컬 전체를 메인으로 쓴다(코러스에서는 뺌). 경계는 50ms 로 부드럽게 섞는다.
    돌려줌: (메인 보컬 mono, 코러스 mono, 보고)"""
    import scipy.ndimage as nd

    def rd2(n):
        y, sr = sf.read(os.path.join(sd, n), dtype="float32", always_2d=True)
        if sr != SR:
            y = torchaudio.functional.resample(torch.from_numpy(y.T.copy()), sr, SR).numpy().T
        return y
    import torchaudio
    V, Ld, B = rd2("vocals.wav"), rd2("lead.wav"), rd2("backing.wav")
    n = min(len(V), len(Ld), len(B), len(voc_dry))
    V, Ld, B, dry = V[:n], Ld[:n], B[:n], voc_dry[:n].astype(np.float32)
    H = int(win * SR); m = n // H
    bad = np.zeros(m, bool)
    for i in range(m):
        sl = slice(i * H, (i + 1) * H)
        ev = float((V[sl] ** 2).mean()); el = float((Ld[sl] ** 2).mean())
        if ev < 1e-6:
            continue
        b = B[sl]; l_, r_ = b[:, 0], b[:, -1]
        if (b ** 2).mean() < ev * 0.1:
            continue
        mid, side = (l_ + r_) / 2, (l_ - r_) / 2
        corr = float(np.corrcoef(l_, r_)[0, 1]) if b.shape[1] > 1 and l_.std() > 0 and r_.std() > 0 else 1.0
        sdb = 10 * np.log10((side ** 2).mean() / ((mid ** 2).mean() + 1e-12) + 1e-12)
        bad[i] = el / ev < lead_ratio and corr >= corr_min and sdb <= side_db
    bad = nd.binary_closing(bad, np.ones(3)) | bad                       # 0.5초 끊김은 이어 붙임
    mask = np.repeat(bad.astype(np.float32), H)
    mask = np.pad(mask, (0, n - len(mask)))
    k = int(0.05 * SR)
    mask = np.convolve(mask, np.ones(k) / k, "same").astype(np.float32)
    vm, bm = V.mean(1), B.mean(1)
    # 되찾은 구간: 보컬 전체(잔향 포함)를 정리본과 비슷한 크기로 맞춰 씀
    g = float(np.sqrt((dry[mask < .5] ** 2).mean() + 1e-10) / np.sqrt((Ld.mean(1)[mask < .5] ** 2).mean() + 1e-10)) if (mask < .5).any() else 1.0
    lead = dry * (1 - mask) + vm * g * mask
    back = bm * (1 - mask)
    spans, i = [], 0
    while i < m:
        if bad[i]:
            j = i
            while j < m and bad[j]:
                j += 1
            spans.append(f"{int(i * win // 60)}:{i * win % 60:04.1f}-{int(j * win // 60)}:{j * win % 60:04.1f}"); i = j
        else:
            i += 1
    return lead.astype(np.float32), back.astype(np.float32), dict(n=len(spans), sec=float(bad.sum() * win), spans=spans)


def cute_body(rb, alpha=1.0, mix=""):
    """몸 벡터 = [멜 평균 128 · 멜 폭 128 · log f0 평균 · 폭]. 귀엽게 = 성도가 작다 = 공명이 alpha 배 높다.
    멜 띠 중심 주파수 축에서 새 값(f) = 옛 값(f / alpha) 로 옮긴다(음높이는 그대로 — 곡의 키는 커버가 정함).
    mix: 학습 가수 몸 벡터를 그 비율로 섞음(공명 옮기기 전에)."""
    rb = np.asarray(rb, np.float32).copy()
    if mix:
        import json
        from soma_flow.models.unified_flow import SING_DIR
        bv = json.load(open(os.path.join(SING_DIR, "body_vectors.json")))
        spk, w = mix.rsplit(":", 1) if ":" in mix else (mix, "0.3")
        o = np.asarray(bv[spk], np.float32); w = float(w)
        rb[:256] = (1 - w) * rb[:256] + w * o[:256]                  # 음색(멜 통계)만 섞고 음높이 통계는 소마 그대로
    if alpha != 1.0:
        from soma_flow.data.nonverbal import warp_mel                              # (이전 버전 모듈 lab_cute) 와 같은 공명 옮기기
        rb[:128] = warp_mel(rb[None, :128], alpha)[0]
        rb[128:256] = warp_mel(rb[None, 128:256], alpha)[0]
    return rb


def fill_gaps(voc, segs, min_s=0.6, max_s=10.0, floor_db=40):
    """기본 구절 나누기(soma_flow.data.audio_utils.phrases)는 짧은 조각·작게 부른 곳을 버린다 → 커버에서는 그 구간이 통째로 빠졌다.
    노래 소리(최대보다 floor_db 이내)가 있는데 어느 구절에도 안 들어간 곳을 찾아 구절로 더한다(너무 길면 나눔)."""
    n = int(SR * .01); k = len(voc) // n
    db = 20 * np.log10(np.sqrt((voc[:k * n].reshape(k, n) ** 2).mean(1)) + 1e-9)
    import scipy.ndimage as nd
    db = nd.uniform_filter1d(db, 5)
    on = db > np.percentile(db, 99) - floor_db
    cov = np.zeros(k, bool)
    for s0, s1 in segs:
        cov[s0 // n:min(k, s1 // n + 1)] = True
    need = on & ~cov
    need = nd.binary_closing(need, np.ones(31)) & ~cov             # 0.3초 안 끊김은 한 덩어리로
    out = list(segs)
    i = 0
    while i < k:
        if not need[i]:
            i += 1; continue
        j = i
        while j < k and need[j]:
            j += 1
        if (j - i) / 100 >= 0.15:
            a = max(0, i - int(min_s * 100 / 2)) if (j - i) / 100 < min_s else i
            b = min(k, max(j, a + int(min_s * 100)))
            step = int(max_s * 100)
            for x in range(a, b, step):
                y = min(b, x + step)
                if y - x >= 15:
                    out.append((max(0, x * n - int(.05 * SR)), min(len(voc), y * n + int(.08 * SR))))
        i = j
    return sorted(out)


def follow_loudness(w, ref, win=0.05):
    """변환 소리 w 의 크기를 원래 보컬 ref 의 크기 흐름에 맞춘다(50ms 창, 부드럽게)."""
    n = min(len(w), len(ref))
    w, ref = w[:n].astype(np.float32), ref[:n].astype(np.float32)
    h = max(1, int(win * SR))
    m = n // h
    if m < 2:
        return w / max(1e-4, np.abs(w).max()) * float(np.abs(ref).max())
    e_w = np.sqrt((w[:m * h].reshape(m, h) ** 2).mean(1) + 1e-10)
    e_r = np.sqrt((ref[:m * h].reshape(m, h) ** 2).mean(1) + 1e-10)
    tot = float(np.sqrt((ref ** 2).mean() + 1e-10) / np.sqrt((w ** 2).mean() + 1e-10))
    g = np.clip(e_r / e_w, tot / 4, tot * 4)                     # 창마다 따라가되 구절 평균의 1/4~4배 안에서
    import scipy.ndimage as nd
    g = np.exp(nd.uniform_filter1d(np.log(g), 5))                  # 250ms 로 부드럽게
    gs = np.interp(np.arange(n), (np.arange(m) + .5) * h, g).astype(np.float32)
    y = w * gs
    pk = float(np.abs(y).max())
    return y / pk * min(pk, .99) if pk > .99 else y


def _artic_arg(a):
    """--artic / --artic-delta → (5,) z 또는 None.
    center = 학습 데이터 평균 0σ · soma = 예전 소마 앵커 · JSON 5개 z.
    --artic-delta 만 주면 기본 기준점(center: 0σ)에 더한다."""
    import json as _j
    v = (a.artic or "none").strip()
    if v == "none" and not a.artic_delta:
        return None
    if v in ("none", "center", "mean"):
        c = np.zeros(5, np.float32)
    elif v == "soma":
        from soma_flow.articulatory.physics_bridge import soma_anchor
        c = soma_anchor()
        c = np.zeros(5, np.float32) if c is None else np.asarray(c, np.float32)
    else:
        c = np.asarray(_j.loads(v), np.float32)
    if a.artic_delta:
        c = c + np.asarray(_j.loads(a.artic_delta), np.float32)
    if c.shape != (5,):
        raise SystemExit("--artic 는 5개 값이어야 합니다")
    return np.clip(c, -4, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("song")
    ap.add_argument("--ckpt", default="gen:v8", help="노래 모델: gen:v8 = 통합 모델 V8(연구 측정 설정, 보코더도 V8) · singvc_….pt = 예전 단독 노래 모델")
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--key", type=float, default=0.0, help="자동 옥타브 맞춤 위에 더할 반음")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sep", default="hq", choices=["hq", "demucs"])
    ap.add_argument("--fit", default="none", choices=["none", "octave", "semitone"],
                    help="none = 자동 키 변경 안 함(수동 --key 만 적용, 기본) · octave = 옥타브만 자동 · semitone = 반음 자동")
    ap.add_argument("--body-base", default="center", choices=["center", "soma"],
                    help="기준 몸 벡터: center = 학습 데이터 평균(bnorm[0], z=0, 기본) · soma = 예전 소마 프리셋(11.5cm·340Hz)")
    ap.add_argument("--cute", type=float, default=1.0, help="기준 몸 벡터의 공명(멜 평균·폭)을 이 배율만큼 높은 주파수로 옮김(기본 1.0 = 변경 없음)")
    ap.add_argument("--body-mix", default="", help="몸 벡터에 섞을 학습 가수 '화자:비율' (기본: 비움, 섞지 않음)")
    ap.add_argument("--body-json", default="", help="258차원 몸 벡터 원값 JSON 파일 경로(지정하면 --body-base/--cute/--body-mix 대신 이 원값을 그대로 사용)")
    ap.add_argument("--artic", default="center", help="발성 기관 상수(V8 노래 입구): center = 평균 0σ(기본) · none = 입력 없음 · soma = 예전 소마 앵커 · JSON 5개 z")
    ap.add_argument("--artic-delta", default="", help="기준점(기본 center 0σ)에 더할 JSON 5개 z")
    ap.add_argument("--body-cfg", type=float, default=1.0, help="몸 CFG 배율: 소마 음색 설정을 세게(1 = 끔). 빈 몸을 학습한 v7 노래 모델에서만 작동")
    ap.add_argument("--repair", type=int, default=1, help="Karaoke 분리가 가운데 메인 보컬을 코러스로 잘못 보낸 구간을 메인으로 되돌림(0 = 끔)")
    ap.add_argument("--backing", default="soma", choices=["soma", "drop", "keep"],
                    help="원곡 코러스: soma = 소마 목소리로 바꿔 섞음 · drop = 뺌 · keep = 원곡 그대로(예전 방식)")
    ap.add_argument("--cshift", type=float, default=1.0, help="발음 특징 뽑기 전 공명을 이 배율로 옮김(>1 = 소마처럼 높게)")
    ap.add_argument("--blur", type=int, default=1, help="원곡 음색 흐리기: 공명을 조금씩 옮긴 N 개 버전의 발음 특징 평균(1 = 끔)")
    ap.add_argument("--win", type=float, default=6.0, help="추론 창 길이(초). 기본 6.0(학습 크롭 4.46초에 가까워 CER·UTMOS·화자 안정성 최적, 기존 12.0)")
    ap.add_argument("--mel-stitch", type=int, default=1, help="1 = 멜 공간 이어붙이기 + 문맥 패딩 청크 보코딩(1.5초 이중 파형 페이징 제거) · 0 = 예전 파형 교차 페이드")
    ap.add_argument("--full-cont", type=int, default=1, help="1 = 트랙 전체 Whisper 1회 추출(encode_long, 창 경계 단절 제거) · 0 = 창마다 추출")
    ap.add_argument("--solver", default="euler", choices=["euler", "midpoint", "heun"], help="Flow ODE 솔버")
    ap.add_argument("--sway", type=float, default=0.0, help="Sway 샘플링 계수(-1.0~0.0, 초반 스텝 집중, 0 = 균등)")
    ap.add_argument("--sharpen", type=float, default=0.0, help="고역 배음 선명화 강도(0 = 끔, 1.0 = 실측 [1,1,1.12,1.85])")
    ap.add_argument("--sat", type=float, default=0.25, help="automix 아날로그 tanh 포화 배율(1.0 = 기존 dr=2.5, 0.25 = 부드러운 포화 기본, 0 = 끔)")
    ap.add_argument("--eq-strength", type=float, default=0.6, help="automix 원곡 LTAS EQ 강도 배율(1.0 = 기존, 0.6 = 기준 음색 보존 기본)")
    ap.add_argument("--vocoder", default="auto", choices=["auto", "ft", "raw"], help="보코더 선택: auto/ft = 세대 이어학습 BigVGAN · raw = NVIDIA 원본 BigVGAN-v2")
    ap.add_argument("--hi-limit", type=float, default=0.02, help="학습 음역 위 프레임이 이 비율을 넘으면 경고/반음 맞춤")
    ap.add_argument("--hi-soft", type=float, default=0.0, help="이 높이(Hz, 키 반영 뒤) 위 고음을 모델 입력에서만 최대 3.5반음 누름(0 = 끔, 기본)")
    ap.add_argument("--pipeline", default="rvc", choices=["rvc", "simple"], help="rvc = RVC Cover Studio 과정 그대로(기본) · simple = 예전 구절 방식")
    ap.add_argument("--takes", type=int, default=4, help="여러 번 변환해 구간별 최선 고르기(RVC 기본 4)")
    ap.add_argument("--bestof", default="mel", choices=["mel", "wav"], help="다중 테이크 결합 방식: mel = 멜 공간 Viterbi 히스테리시스 결합 + 단일 보코딩(기본) · wav = 예전 파형 best_of_worker")
    ap.add_argument("--humanize", type=float, default=0.0, help="음높이 다듬기 세기(0 = 끔, 기본; 실사 보컬에 WORLD DIO 재합성 오염 방지)")
    ap.add_argument("--pitchfix", type=float, default=0.0, help="음정 보정 기준 반음(0 = 끔, 기본; Praat PSOLA 스파이크 주입 및 UTMOS 저하 방지)")
    ap.add_argument("--automix", type=float, default=1.0, help="자동 믹싱 세기(0 = 끔)")
    ap.add_argument("--human-feel", type=float, default=1.0, help="숨소리·더블링·아날로그 질감(0 = 끔)")
    ap.add_argument("--auto-gain", type=int, default=1)
    ap.add_argument("--auto-dereverb", type=int, default=1, help="곡 분석으로 잔향 제거본 사용 여부 결정(0 = 항상 잔향 제거본)")
    ap.add_argument("--video", type=int, default=0, help="영상(mp4)·썸네일까지")
    ap.add_argument("--lyrics", type=int, default=1, help="영상에 가사 자막")
    ap.add_argument("--title", default="")
    ap.add_argument("--image", default="", help="영상 배경/썸네일 그림")
    a = ap.parse_args()
    if a.pipeline == "rvc":
        from soma_flow.synthesis.cover_pipeline import run
        return run(a)
    name = os.path.splitext(os.path.basename(a.song))[0]
    out = a.out or os.path.join(COVERS_DIR, name)
    os.makedirs(out, exist_ok=True)
    dev = torch.device(a.dev)
    import torchaudio
    import soma_flow.training.singing_data as T
    from soma_flow.models import singing_content as C
    from soma_flow.models.singing import SingVC
    from soma_flow.data.audio_utils import phrases, separate
    from soma_flow.synthesis.infer import soma_body_raw
    from soma_flow.models.vocoder import mel as to_mel
    import soma_flow.models.vocoder as V

    src = os.path.join(out, "source" + os.path.splitext(a.song)[1])
    if not os.path.exists(src):
        shutil.copy(a.song, src)
    print("1) 보컬 분리", flush=True)
    voc = acc = None
    SEP_PY, SEP_MD = os.path.join(SOMA_EXT_ROOT, r"sepenv\Scripts\python.exe"), os.path.join(SOMA_EXT_ROOT, r"sep_models")
    WK = os.path.join(SOMA_EXT_ROOT, r"RVC-CoverStudio\workers\clean_sep_worker.py")
    if a.sep == "hq" and all(os.path.exists(x) for x in (SEP_PY, SEP_MD, WK)):
        sd = os.path.join(out, "stems_hq")
        if not os.path.exists(os.path.join(sd, "vocals_dry.wav")):
            import subprocess
            r_ = subprocess.run([SEP_PY, WK, src, sd, SEP_MD, "0.5"], capture_output=True, text=True, encoding="utf-8", errors="ignore")
            if r_.returncode != 0:
                print("   [고품질 분리 실패 → Demucs]", r_.stderr[-500:], flush=True)
        if os.path.exists(os.path.join(sd, "vocals_dry.wav")):
            def _rd(p):
                y_, sr_ = sf.read(p, dtype="float32", always_2d=True); y_ = y_.mean(1)
                return y_ if sr_ == SR else torchaudio.functional.resample(torch.from_numpy(y_), sr_, SR).numpy()
            voc, acc = _rd(os.path.join(sd, "vocals_dry.wav")), _rd(os.path.join(sd, "inst.wav"))
            print("   MelBand Roformer + 코러스 제거 + 잔향 절반 제거", flush=True)
    if voc is None:
        voc, acc = separate(src, dev)
        print("   Demucs htdemucs_ft", flush=True)
    torch.cuda.empty_cache()
    # 코러스(화음·겹쳐 부른 소리): 원곡 가수 목소리라 반주에 그대로 섞으면 그 구간만 원곡 목소리가 들린다(11/24 SzszEDwLL2c 2:57)
    bk = None
    if a.sep == "hq" and os.path.exists(os.path.join(out, "stems_hq", "backing.wav")) and a.backing != "keep":
        bk = _rd(os.path.join(out, "stems_hq", "backing.wav"))
        acc = _rd(os.path.join(out, "stems_hq", "inst_only.wav"))          # 순수 악기만
        print(f"   코러스: {'소마 목소리로 바꿔 섞음' if a.backing == 'soma' else '뺌'}", flush=True)
    if a.sep == "hq" and a.repair and os.path.exists(os.path.join(out, "stems_hq", "backing.wav")):
        voc, bk_fix, rep = repair_lead(os.path.join(out, "stems_hq"), voc)
        if bk is not None:
            bk = bk_fix
        else:                                          # 코러스 원곡 그대로(keep): 되찾은 부분이 반주에 겹치지 않게
            io_ = _rd(os.path.join(out, "stems_hq", "inst_only.wav")); L_ = min(len(io_), len(bk_fix))
            acc = io_[:L_] + bk_fix[:L_]
        print(f"   메인 보컬 되찾기: 코러스로 잘못 나뉜 구간 {rep['n']}곳 · {rep['sec']:.1f}초 {rep['spans'][:8]}", flush=True)
    tracks = [("lead", voc)] + ([("back", bk)] if bk is not None and a.backing == "soma" else [])

    s, _ = T.load_norms()
    mnorm = tuple(t.to(dev) for t in s["mnorm"]); bnorm = tuple(t.to(dev) for t in s["bnorm"])
    from soma_flow.models.singing import resolve
    model, voc_gen = resolve(a.ckpt, dev, T.CK); model.eval()
    T.BODY_CFG = a.body_cfg
    from soma_flow.synthesis.viz import V as _V
    _V.attach(model); _V.ctx = dict(take=1, ntake=1, track="lead")
    if a.body_json:
        import json as _json
        rb = np.asarray(_json.load(open(a.body_json, encoding="utf-8")), np.float32)
        if rb.shape != (258,):
            raise ValueError(f"--body-json 은 258차원 배열이어야 합니다(받은 {rb.shape})")
        print(f"   목소리: 258차원 몸 벡터 원값 직접 사용 ({a.body_json}, f0={float(np.exp(rb[256])):.1f}Hz)", flush=True)
    else:
        if getattr(a, "body_base", "center") == "soma":
            rb = soma_body_raw("cpu")
        else:
            rb = bnorm[0].detach().cpu().numpy().astype(np.float32)
        if a.cute != 1.0 or a.body_mix:
            rb = cute_body(rb, a.cute, a.body_mix)
            print(f"   목소리({getattr(a, 'body_base', 'center')}): 공명 x{a.cute:g}" + (f" · 섞은 가수 {a.body_mix}" if a.body_mix else ""), flush=True)
    body = {"x": np.asarray(rb, np.float32).tolist()}
    from soma_flow.synthesis.pitch_rmvpe import f0_mel
    vmax = float(np.abs(voc).max())

    # 곡 전체 음높이로 옥타브 하나만 정한다(구절마다 바뀌면 어색) — 메인 보컬 기준
    allf = []
    items = []
    for tn, trk in tracks:
        segs, _ = phrases(trk, min_s=2.5, max_s=12.0, target_s=7.0)
        n0 = len(segs)
        segs = fill_gaps(trk, segs)
        print(f"2) [{tn}] 구절 {len(segs)}개 (학습용 구절 나누기 {n0}개 + 빠진 노래 구간 메움 {len(segs) - n0}개)", flush=True)
        floor = .02 if tn == "lead" else max(.005, .03 * vmax)                # 코러스는 메인 최대의 3% 아래 조각은 버림(새는 잡음)
        for i, (s0, s1) in enumerate(segs):
            s44 = trk[s0:s1].astype(np.float32)
            pk = float(np.abs(s44).max())
            if pk < floor:
                continue
            s44n = s44 / pk * .9
            s16 = torchaudio.functional.resample(torch.from_numpy(s44n), SR, 16000).numpy()
            with torch.inference_mode():
                m = to_mel(torch.from_numpy(s44n).to(dev)[None])[0].T.cpu().numpy()
            f, how = f0_mel(s16, len(m), dev=str(dev))
            if (f > 1).mean() < (.03 if tn == "lead" else .2):            # 코러스는 음이 잡힌 조각만
                continue
            cont = blur_content(C, s16, dev, a.blur, a.cshift)
            p = os.path.join(out, "_tmp", f"{tn}_{i:04d}.npz")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez(p, mel=m.astype(np.float16), f0=f.astype(np.float16), cont=C.project(cont, C.PCA_PATH))
            items.append((tn, s0, s1, pk, p, f))
            if tn == "lead":
                allf.append(f[f > 1])
    fa = np.concatenate(allf)
    if a.fit == "none":
        k0 = float(a.key)
        inst_shift = int(round(a.key))
    else:
        k0 = T.auto_key(fa, float(rb[-2]))
        try:
            from soma_flow.data.singing_hi_index import load as _hl
            top = float(_hl()["range"]["p99_p95"])           # 학습 구절 95%의 최고음 쪽(p99) = 모델이 본 음 상한(대략)
        except Exception:
            top = 600.0
        over = lambda k: float((fa * 2 ** (k / 12) > top).mean())
        inst_shift = 0
        if a.key:
            k0 += a.key
            if a.fit == "semitone":
                inst_shift = int(a.key)
        elif a.fit == "semitone" and over(k0) > a.hi_limit:
            best = min(range(-7, 1), key=lambda s_: max(0.0, over(k0 + s_) - a.hi_limit) + 0.004 * abs(s_))   # 음역 위 비율 최소, 비슷하면 덜 옮김
            k0 += best; inst_shift = best
        print(f"   학습 음역 상한 약 {top:.0f}Hz · 원래 키에서 그 위 프레임 {over(T.auto_key(fa, float(rb[-2]))):.1%} → 고른 키에서 {over(k0):.1%} · 음높이 {how}", flush=True)
        if over(k0) > a.hi_limit and not inst_shift:
            sug = min(range(-7, 1), key=lambda s_: max(0.0, over(k0 + s_) - a.hi_limit) + 0.004 * abs(s_))
            print(f"   [주의] 음역 위 고음이 많습니다 → --fit semitone (또는 --key {sug} --fit semitone) 을 권장", flush=True)
    print(f"3) 변환 · 키 {k0:+.0f}반음 (반주 {inst_shift:+d}) · 구절 {len(items)}개 (코러스 {sum(1 for x in items if x[0] == 'back')}개)", flush=True)
    art = _artic_arg(a)
    if art is not None and getattr(model, "art", None) is None:
        print("   [주의] 이 노래 모델에는 발성 기관 입구가 없어 --artic 을 무시합니다", flush=True); art = None
    elif art is not None:
        print(f"   발성 기관 상수(z): {[round(float(v), 3) for v in art]}", flush=True)
    mels = []
    for j, (tn, s0, s1, pk, p, f) in enumerate(items):
        it = T.item(dict(path=p, spk="x", band=128), body, bnorm, crop=0)
        _V.begin(j=j, nwin=len(items), t0=round(s0 / SR, 2), t1=round(s1 / SR, 2), method="rmvpe", temp=a.temp)
        mels.append(T.convert(model, it, mnorm, bnorm, rb, k0, dev, steps=a.steps, temp=a.temp, art=art))
        _d = np.load(p); _V.end(mel_in=_d["mel"].astype(np.float32), mel_out=mels[-1], f0=f, key=k0)
        if j % 10 == 0:
            print(f"   {j}/{len(items)}", flush=True)
    del model; torch.cuda.empty_cache()

    print("4) 노래 보코더", flush=True)
    os.environ["LUNA_GEN"] = voc_gen; V._m.clear()                  # 통합 모델은 그 세대 보코더, 단독 노래 모델은 노래 보코더
    soma = np.zeros(len(voc), np.float32)
    back = np.zeros(len(voc), np.float32)
    src_of = dict(tracks)
    for (tn, s0, s1, pk, p, f), m in zip(items, mels):
        w = V.vocode(m, dev).astype(np.float32)
        ref = src_of[tn]
        n = min(len(w), s1 - s0, len(ref) - s0, len(voc) - s0)
        # 원래 보컬의 크기 흐름(50ms)을 따라가게 맞춤 — 구절 최고점 하나로 맞추면 튀는 소리 하나 때문에 구절 전체가 작아졌다
        w = follow_loudness(w[:n], ref[s0:s0 + n])
        fd = min(441, n // 4)
        if fd > 0:
            w[:fd] *= np.linspace(0, 1, fd); w[-fd:] *= np.linspace(1, 0, fd)
        (soma if tn == "lead" else back)[s0:s0 + n] += w
    if inst_shift:
        import librosa
        acc = librosa.effects.pitch_shift(acc.astype(np.float32), sr=SR, n_steps=inst_shift, res_type="soxr_hq")
    if back.any():                                    # 소마 코러스는 이미 키를 옮겨 변환했으니 반주 음높이 옮김 뒤에 섞음
        sf.write(os.path.join(out, "soma_backing.wav"), back, SR)
        L_ = min(len(acc), len(back)); acc = acc.copy(); acc[:L_] += back[:L_]
    L = min(len(soma), len(acc))
    mix = soma[:L] + acc[:L]
    mix = mix / max(1.0, float(np.abs(mix).max()) / .98)
    sf.write(os.path.join(out, "soma_vocal.wav"), soma, SR)
    sf.write(os.path.join(out, "soma_cover.wav"), mix, SR)
    shutil.rmtree(os.path.join(out, "_tmp"), ignore_errors=True)
    print("끝:", out, flush=True)


if __name__ == "__main__":
    main()

