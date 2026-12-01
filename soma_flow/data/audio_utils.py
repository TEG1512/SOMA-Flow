"""보컬 분리 및 구절 분할 유틸리티.

노래 음색 변환(synthesis/cover.py)에서 로컬 오디오 파일의 보컬·반주 분리와
숨 쉬는 골짜기 기준 구절 분할에 사용하는 순수 신호처리 함수만 모아 두었습니다.
"""
import os

import numpy as np
import soundfile as sf
import torch

from soma_flow.data.audio_spec import SR

_demucs = {}


def separate(wav, dev):
    """로컬 오디오 파일(wav)을 Demucs(htdemucs_ft)로 보컬과 반주로 분리한다.

    Returns:
        (vocals, accomp): 각각 44.1kHz mono float32 ndarray.
    """
    d = os.path.dirname(wav)
    vp, ap = os.path.join(d, "vocals.wav"), os.path.join(d, "accomp.wav")
    if os.path.exists(vp) and os.path.exists(ap):
        return sf.read(vp, dtype="float32")[0], sf.read(ap, dtype="float32")[0]
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    if "m" not in _demucs:
        _demucs["m"] = get_model("htdemucs_ft").eval()
    m = _demucs["m"]
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    t = torch.from_numpy(x.T.copy())
    if sr != m.samplerate:
        import torchaudio
        t = torchaudio.functional.resample(t, sr, m.samplerate)
    ref = t.mean(0)
    t = (t - ref.mean()) / (ref.std() + 1e-8)
    with torch.inference_mode():
        out = apply_model(m, t[None], device=dev, shifts=1, split=True, overlap=0.25, segment=7.8)[0]
    out = out * ref.std() + ref.mean()
    vi = m.sources.index("vocals")
    voc = out[vi].mean(0)
    acc = sum(out[i] for i in range(len(m.sources)) if i != vi).mean(0)
    if m.samplerate != SR:
        import torchaudio
        voc = torchaudio.functional.resample(voc, m.samplerate, SR)
        acc = torchaudio.functional.resample(acc, m.samplerate, SR)
    voc, acc = voc.numpy().astype(np.float32), acc.numpy().astype(np.float32)
    sf.write(vp, voc, SR)
    sf.write(ap, acc, SR)
    return voc, acc


def phrases(voc, min_s=3.0, max_s=12.0, target_s=7.0):
    """노래 보컬에서 '숨 쉬는 골짜기'(앞뒤 0.5초 최대보다 10dB 이상 작은 곳)를 찾아 구절로 자른다.

    목표 길이(target_s) 근처에서 min_s~max_s 안의 가장 깊은 골짜기를 고르며, 간주 구간은 제외한다.
    """
    import scipy.ndimage as nd
    n = int(SR * 0.01)
    k = len(voc) // n
    db = 20 * np.log10(np.sqrt((voc[:k * n].reshape(k, n) ** 2).mean(1)) + 1e-9)
    db = nd.uniform_filter1d(db, 5)
    top = np.percentile(db, 99)
    sing = db > top - 25
    loc_max = nd.maximum_filter1d(db, 101)
    depth = loc_max - db                                  # 골짜기 깊이
    cand = np.where((depth > 10) & (nd.minimum_filter1d(db, 9) == db))[0]
    out, i = [], 0
    while i < k:
        if not sing[i]:
            i += 1
            continue
        lo, hi = i + int(min_s * 100), i + int(max_s * 100)
        if lo >= k:
            if (k - i) / 100 >= min_s:
                out.append((i, k))
            break
        c = cand[(cand >= lo) & (cand <= min(hi, k - 1))]
        silent = np.where(~sing[i:min(hi, k)])[0]
        if len(silent) and silent[0] >= min_s * 100:      # 간주·긴 쉼이 먼저 오면 거기서
            j = i + int(silent[0])
        elif len(c):
            score = depth[c] - np.abs(c - (i + target_s * 100)) / 100 * 1.5
            j = int(c[np.argmax(score)])
        elif len(silent):
            i += int(silent[0]) + 1
            continue                                      # min_s 도 안 돼 끊기는 조각은 버림
        else:
            j = min(hi, k)
        out.append((i, j))
        i = j + 1
    res = []
    for a, b in out:
        if b - a >= min_s * 100 and sing[a:b].mean() > 0.6:
            res.append((max(0, a * n - int(0.05 * SR)), min(len(voc), b * n + int(0.08 * SR))))
    return res, db
