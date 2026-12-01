"""v7 목소리 상태(겹쳐 말하기): 웃으며 · 울먹이며 · 속삭이며 · 숨차게 · 한숨 섞어 · 훌쩍이며 · 떨며 · 소리치며.

예전 비언어 기호([웃음] [숨] …)는 말과 말 '사이'에 끼는 소리였다. 상태는 말소리 '위에' 겹친다.
  학습: 녹음마다 프레임 단위 상태 값(0~1)을 미리 재 둔다(soma_flow.models.ssl_units extract 가 HuBERT 단위와 함께)
        - AudioSet 으로 학습된 AST(MIT/ast-finetuned-audioset-10-10-0.4593)의 소리 종류 확률
        - 떨림은 AudioSet 에 없어서 음높이 곡선의 4~8Hz 흔들림으로 직접 잰다
        → 말하는 법 모델이 음소마다 [상태 8개] 를 입력으로 받는다(MAS 정렬로 프레임 → 음소 평균).
  합성: 문장 안에 구간 태그를 쓴다.
        [웃으며]진짜 왜 그래[/웃으며]        [울먹이며:0.7]나 괜찮아…[/울먹이며]       [속삭이며]비밀이야[/속삭이며]
        한 번 나는 소리: [훌쩍] (훌쩍임) · [흐느낌] (울며 숨) · [헐떡] (숨참) · [키득] (웃음 섞인 숨)
        → 기존 비언어 기호 자리([숨]/[한숨]/[킥킥])에 상태를 얹어서 낸다(기호 목록을 바꾸지 않아 예전 모델과 호환)."""
import re

import numpy as np

CH = ["laugh", "cry", "whisper", "breathless", "sigh", "sniff", "tremble", "shout"]
C = len(CH)
KO = {"웃으며": 0, "웃으면서": 0, "울먹이며": 1, "울면서": 1, "울먹": 1, "속삭이며": 2, "속삭이듯": 2, "숨차게": 3, "헐떡이며": 3,
      "한숨섞어": 4, "한숨 섞어": 4, "훌쩍이며": 5, "떨며": 6, "떨면서": 6, "소리치며": 7, "외치며": 7}

# AudioSet(AST) 분류 번호 → 상태 채널 (같은 채널에 여러 개면 최댓값)
AUDIOSET = {0: [16, 18, 19, 20, 21],          # Laughter · Giggle · Snicker · Belly laugh · Chuckle
            1: [22, 24, 25],                  # Crying/sobbing · Whimper · Wail/moan
            2: [15],                          # Whispering
            3: [45, 44, 41],                  # Pant · Gasp · Breathing
            4: [26],                          # Sigh
            5: [50],                          # Sniff
            7: [8, 14]}                       # Shout · Screaming
AST_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"

# 한 번 나는 소리 → (기존 비언어 표기, {채널: 값})
EVENTS = {"[훌쩍]": ("[숨]", {5: 1.0, 1: 0.5}), "[흐느낌]": ("[한숨]", {1: 1.0}), "[헐떡]": ("[숨]", {3: 1.0}),
          "[키득]": ("[킥킥]", {0: 1.0})}

_OPEN = re.compile(r"\[(" + "|".join(sorted(map(re.escape, KO), key=len, reverse=True)) + r")(?::([0-9.]+))?\]")
_CLOSE = re.compile(r"\[/(" + "|".join(sorted(map(re.escape, KO), key=len, reverse=True)) + r")\]")


_PAT = re.compile("|".join([_OPEN.pattern, _CLOSE.pattern] + [re.escape(k) for k in EVENTS]))


def _sq(t):
    return re.sub(r"\s+", " ", t).strip()


def parse(text):
    """태그 문장 → (공백 정리 전 문장, [(시작 글자, 끝 글자, 채널, 값)])  위치는 정리 전 문장 기준"""
    spans, open_, raw, i = [], {}, "", 0
    for m in _PAT.finditer(text):
        raw += text[i:m.start()]
        tok = m.group(0)
        if tok in EVENTS:
            rep, ch = EVENTS[tok]
            s = len(raw); raw += " " + rep + " "
            spans += [(s, len(raw), c, v) for c, v in ch.items()]
        elif tok.startswith("[/"):
            c = KO[tok[2:-1]]
            if c in open_:
                s, v = open_.pop(c); spans.append((s, len(raw), c, v))
        else:
            mo = _OPEN.match(tok)
            open_[KO[mo.group(1)]] = (len(raw), float(mo.group(2)) if mo.group(2) else 1.0)
        i = m.end()
    raw += text[i:]
    spans += [(s, len(raw), c, v) for c, (s, v) in open_.items()]      # 닫지 않은 태그는 문장 끝까지
    return raw, spans


def clean_text(text):
    return _sq(parse(text)[0])


def _n_ids(prefix, to_ids):
    """앞부분 글자들이 음소 몇 개가 되는지(문장 끝 기호는 빼고)"""
    from soma_flow.text.korean import ID
    ids = list(to_ids(prefix)[0]) if prefix.strip() else []
    end = {ID[s] for s in (",", ".", "?", "!", "_", "<eos>") if s in ID}
    while ids and ids[-1] in end:
        ids.pop()
    return len(ids)


def phone_states(text, n, to_ids=None):
    """태그 문장 → (태그 뺀 문장, (n, C) 음소별 상태). n = 태그 뺀 문장을 음소로 바꾼 길이."""
    if to_ids is None:
        from soma_flow.text.korean import to_ids_ex as to_ids
    raw, spans = parse(text)
    S = np.zeros((n, C), np.float32)
    for s, e, c, v in spans:
        a = _n_ids(_sq(raw[:s]), to_ids)
        b = _n_ids(_sq(raw[:e]), to_ids)
        a, b = min(a, n - 1), min(max(b, a + 1), n)
        S[a:b, c] = np.maximum(S[a:b, c], v)
    return _sq(raw), S


def tremble(f0, hop_s=512 / 44100, win_s=0.7):
    """음높이 곡선의 규칙적인 4~8Hz 흔들림(떨리는 목소리) 세기(0~1), 프레임마다.
    조건: 창 전체가 유성음 · 옥타브 튐 없음 · 흔들림 힘이 4~8Hz 에 몰려 있음(규칙적) → 억양 변화·음높이 오류는 0."""
    f0 = np.asarray(f0, np.float32)
    n = len(f0)
    out = np.zeros(n, np.float32)
    v = f0 > 1
    w = max(16, int(win_s / hop_s))
    if v.sum() < w:
        return out
    lf = np.log(np.where(v, f0, 1.0))
    fs = 1 / hop_s
    freqs = np.fft.rfftfreq(w, 1 / fs)
    band = (freqs >= 4) & (freqs <= 8)
    fast = freqs >= 2.5
    win = np.hanning(w)
    k = 9
    for s0 in range(0, n - w + 1, w // 4):
        if not v[s0:s0 + w].all():
            continue
        x = lf[s0:s0 + w].astype(np.float64)
        if np.abs(np.diff(x)).max() > 0.15:                       # 260센트 넘는 급변 = 음높이 추정 오류
            continue
        xp = np.pad(x, (k // 2, k // 2), mode="edge")
        x = x - np.convolve(xp, np.ones(k) / k, "valid")          # 느린 억양 흐름을 빼고 빠른 흔들림만
        X = np.abs(np.fft.rfft(x * win)) ** 2
        tot = X[fast].sum()
        if tot <= 0:
            continue
        ratio = X[band].sum() / tot                                # 빠른 흔들림 중 4~8Hz 비율(규칙성)
        cents = 2 * np.sqrt(X[band].max()) / win.sum() * 1731.2   # 흔들림 진폭(로그 음높이) → 센트
        val = float(np.clip((cents - 8) / 22, 0, 1)) * float(np.clip((ratio - 0.45) / 0.3, 0, 1))
        out[s0:s0 + w] = np.maximum(out[s0:s0 + w], val)
    return out * v
