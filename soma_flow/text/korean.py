"""한국어 문장 → 발음 기호(음소) 열. engine/korean.py 의 표준 발음 규칙(연음·비음화·경음화·ㄴ첨가 등)을 거친 '실제 소리' 기준.

토큰 종류
  초성 19종(+ 설측 ㄹㄹ) · 반모음(j, w, ɰ) · 단모음 7종 · 받침 7종(대표음) · 경계(띄어쓰기 _ , 쉼표 , 마침 . 물음 ? 느낌 !)
  각 음소에는 '강세구 안 위치'와 '문장 내 위치' 같은 운율 단서를 따로 붙인다(억양 학습용)."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from soma_flow.physics import korean_phones as korean  # noqa: E402

ONSETS = list('ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅈㅉㅊㅋㅌㅍㅎ') + ['ㄹㄹ']
GLIDE = {'i': 'j', 'u': 'w', 'o': 'w', 'eu': 'ɰ'}
VOWELS = ['a', 'eo', 'o', 'u', 'eu', 'i', 'e']
CODAS = ['ㄱ', 'ㄴ', 'ㄷ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅇ']
BOUND = ['_', ',', '.', '?', '!']
SYMS = ['<pad>', '<bos>', '<eos>'] + ['O' + c for c in ONSETS] + ['j', 'w', 'ɰ'] + ['V' + v for v in VOWELS] + \
       ['C' + c for c in CODAS] + BOUND + ['<laugh>']      # <laugh> 는 맨 끝에(예전 모델의 기호 번호가 그대로 유지되게)
ID = {s: i for i, s in enumerate(SYMS)}
LAUGH_MARK = '[웃음]'
TAGS = {'[웃음]': '<laugh>', '[숨]': '<breath>', '[음]': '<hmm>', '[킥킥]': '<giggle>', '[한숨]': '<sigh>'}
_TAG_RE = None      # 문장 중간 웃음 표기. KsponSpeech 의 'l/' 도 이것으로 바뀐다
# 음소 종류(0 경계·특수, 1 초성, 2 반모음, 3 모음, 4 받침)
KIND = [0, 0, 0] + [1] * len(ONSETS) + [2] * 3 + [3] * len(VOWELS) + [4] * len(CODAS) + [0] * len(BOUND) + [0]

# ── v5: 일본어·영어 기호 (목록 맨 끝에 붙인다 → 예전 모델의 기호 번호는 그대로) ──────────────
JA_PH = ['a', 'i', 'u', 'e', 'o', 'A', 'I', 'U', 'E', 'O', 'N', 'cl', 'k', 'ky', 'g', 'gy', 's', 'sh', 'z', 'j', 't', 'ts', 'ch',
         'ty', 'd', 'dy', 'n', 'ny', 'h', 'hy', 'f', 'b', 'by', 'p', 'py', 'm', 'my', 'r', 'ry', 'w', 'y', 'v']
EN_V = ['AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW']
EN_C = ['B', 'CH', 'D', 'DH', 'F', 'G', 'HH', 'JH', 'K', 'L', 'M', 'N', 'NG', 'P', 'R', 'S', 'SH', 'T', 'TH', 'V', 'W', 'Y', 'Z', 'ZH']
_X = ['<ja>', '<en>'] + ['J' + p for p in JA_PH] + ['E' + v + s for v in EN_V for s in ('0', '1')] + ['E' + c for c in EN_C]
_XK = [0, 0] + [3 if p.lower() in 'aiueo' else 4 if p in ('N', 'cl') else 2 if p in ('w', 'y') else 1 for p in JA_PH] + \
      [3] * (len(EN_V) * 2) + [2 if c in ('W', 'Y') else 1 for c in EN_C]
SYMS += _X
KIND += _XK
# ── v6b: 비언어 소리 기호 (맨 끝에 붙인다 → 예전 번호 그대로) ────────────────────────────────
#   [숨] 들숨 · [음] 입 다물고 '음/흠' 하는 머뭇거림 · [킥킥] 짧은 킥킥·히히 · [한숨] 하아·휴·어휴
NV_SYMS = ['<breath>', '<hmm>', '<giggle>', '<sigh>']
SYMS += NV_SYMS
KIND += [0] * len(NV_SYMS)
ID = {s: i for i, s in enumerate(SYMS)}

_NUM = {'0': '영', '1': '일', '2': '이', '3': '삼', '4': '사', '5': '오', '6': '육', '7': '칠', '8': '팔', '9': '구'}


def normalize(t):
    t = re.sub(r'\d', lambda m: _NUM[m.group(0)], t)
    t = re.sub(r'[~…]+', '.', t)
    t = re.sub(r'[^가-힣 ,.?!]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


LAUGH = {'ㅋ': '키킥', 'ㅎ': '헤헤'}
_NATIVE1 = ['', '한', '두', '세', '네', '다섯', '여섯', '일곱', '여덟', '아홉']
_NATIVE10 = ['', '열', '스물', '서른', '마흔', '쉰', '예순', '일흔', '여든', '아흔']
_COUNTER = '개|명|시|살|번|마리|잔|권|장|송이|그릇|사람|가지|군데|달|시간'
_SINO = ['', '일', '이', '삼', '사', '오', '육', '칠', '팔', '구']


def _sino(n):
    if n == 0:
        return '영'
    out = ''
    for unit, name in ((100000000, '억'), (10000, '만'), (1000, '천'), (100, '백'), (10, '십'), (1, '')):
        q, n = divmod(n, unit)
        if q:
            out += (_sino(q) if q >= 10 else ('' if q == 1 and name in ('십', '백', '천', '만') else _SINO[q])) + name
    return out


def numbers(t):
    """3개→세 개, 20살→스무 살, 123→백이십삼, 3.5→삼 점 오"""
    def nat(m):
        n = int(m.group(1))
        if not 0 < n < 100:
            return _sino(n) + ' ' + m.group(2)
        w = _NATIVE10[n // 10] + _NATIVE1[n % 10]
        w = {'스물': '스무'}.get(w, w)
        return w + ' ' + m.group(2)
    t = re.sub(r'(\d+)\s*(' + _COUNTER + ')', nat, t)
    t = re.sub(r'(\d+)\.(\d+)', lambda m: _sino(int(m.group(1))) + ' 점 ' + ''.join(_SINO[int(c)] or '영' for c in m.group(2)), t)
    return re.sub(r'\d+', lambda m: _sino(int(m.group(0))), t)


def spoken(text):
    """방송 구어 표기 → (정리된 문장, {음절 번호: 늘이는 배율})
       ㅋㅋ→키킥, ㅎㅎ→헤헤(웃음 소리), "그치~"·"안녕~~" 처럼 음절 뒤 ~ 는 그 음절을 길게(1개 ×1.6, 2개 이상 ×2.2 — 더 길면 발음이 뭉개짐)."""
    t = numbers(text)                                               # 숫자를 먼저 한글로(음절 번호가 어긋나지 않게)
    t = re.sub(r'([ㅋㅎ])\1+', lambda m: ', ' + LAUGH[m.group(1)] + ', ', t)   # 웃음은 따로 숨 끊는 자리
    t = re.sub(r'[ㅋㅎㄱ-ㅎㅏ-ㅣ]', ' ', t)
    marks, k, i = {}, -1, 0
    while i < len(t):
        ch = t[i]
        if '가' <= ch <= '힣':
            k += 1
        elif ch == '~' and k >= 0:
            j = i
            while j < len(t) and t[j] == '~':
                j += 1
            marks[k] = 1.6 if j - i == 1 else 2.2
            i = j
            continue
        i += 1
    t = re.sub(r'~+(?=\s*(?:[,.?!]|$))', '', t)          # 문장부호 앞·문장 끝 ~ 는 늘이기만(문장 끝이 쉼표가 되지 않게)          # 문장부호 바로 앞 ~ 는 늘이기만 하고 부호는 그대로
    t = re.sub(r'~+', ',', t)                         # 그 밖의 ~ 는 짧게 쉬는 자리
    return t, marks


def to_ids(text):
    ids, pos, _ = to_ids_ex(text)
    return ids, pos


def to_ids_ex(text):
    """문장 속 비언어 표기([웃음] [숨] [음] [킥킥] [한숨] 또는 <laugh> 등)를 기호로 넣는다. 나머지는 _to_ids_one 과 같다."""
    global _TAG_RE
    for k, v in TAGS.items():                                  # <breath> 처럼 기호 이름으로 써도 된다
        text = text.replace(v, ' ' + k + ' ')
    if _TAG_RE is None:
        _TAG_RE = re.compile("(" + "|".join(re.escape(k) for k in TAGS) + ")")
    if not _TAG_RE.search(text):
        return _seq(text)
    bits = _TAG_RE.split(text)
    parts = [p.strip() for p in bits[0::2]]
    tags = [TAGS[t] for t in bits[1::2]]
    ids, pos, st = [ID['<bos>']], [], [1.]
    ends = None
    for i, p in enumerate(parts):
        if _has_word(p):
            a, b, c = _seq(p)
            ends = b[0][2]                                     # 문장 끝 종류는 마지막 조각(의문·감탄)을 따른다
            a, b, c = a[1:-1], b[1:-1], c[1:-1]
            if i < len(parts) - 1 and a and a[-1] == ID['.'] and not re.search(r'[.!?]\s*$', p):
                a = a[:-1] + [ID['_']]                          # 웃음 앞 자동 마침표 → 띄어쓰기 경계(문장이 이어짐)
            ids += a; pos += b; st += c
        if i < len(parts) - 1:
            ids.append(ID[tags[i]]); pos.append((1., i / max(1, len(parts) - 1), 0.)); st.append(1.)
    e = ends or 0.
    pos = [(0., 0., e)] + [(x, y, e) for x, y, _ in pos]
    ids.append(ID['<eos>']); pos.append((1., 1., e)); st.append(1.)
    return ids, pos, st


def _to_ids_one(text):
    """→ (ids, pos, stretch) ; pos[k] = (강세구 안 음절 위치 0~1, 문장 내 위치 0~1, 문장 끝 종류 0평서/1의문/2감탄)
       stretch[k] = 그 음소 길이 배율(말끝 늘이기 '~' 가 붙은 음절의 모음·받침만 1 보다 큼)"""
    text, marks = spoken(text)
    _, aps = korean.analyze(normalize(text))
    end = {'?': 1, '!': 2}.get(next((a['pu'] for a in reversed(aps) if a['pu']), '.'), 0)
    ids, pos, st = [ID['<bos>']], [(0., 0., end)], [1.]
    nsyl = max(1, sum(len(a['syl']) for a in aps))
    k = 0
    for ai, ap in enumerate(aps):
        m = len(ap['syl'])
        for i, s in enumerate(ap['syl']):
            p = (i / max(1, m - 1), k / max(1, nsyl - 1), end)
            x = marks.get(k, 1.)
            if s['ll']:
                ids.append(ID['Oㄹㄹ']); pos.append(p); st.append(1.)
            elif s['onset']:
                ids.append(ID['O' + s['onset']]); pos.append(p); st.append(1.)
            vs = s['vowels']
            if len(vs) > 1:
                ids.append(ID[GLIDE.get(vs[0], 'j')]); pos.append(p); st.append(1.)
            ids.append(ID['V' + vs[-1]]); pos.append(p); st.append(x)
            if s['coda']:
                ids.append(ID['C' + s['coda']]); pos.append(p); st.append(1. + (x - 1.) * .4)
            k += 1
        b = ap['pu'] if ap['pu'] in BOUND else ('_' if ai < len(aps) - 1 else '.')
        ids.append(ID[b]); pos.append((1., k / max(1, nsyl - 1), end)); st.append(1.)
    ids.append(ID['<eos>']); pos.append((1., 1., end)); st.append(1.)
    return ids, pos, st


# ── v5: 언어 판별과 일본어·영어 발음 ──────────────────────────────────
_HANGUL = re.compile(r'[가-힣ㄱ-ㅎㅏ-ㅣ]')
_KANA = re.compile(r'[\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f]')
_HAN = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf々〆]')
_LATIN = re.compile(r'[A-Za-z]')
_g2p_en = None


def _has_word(t):
    return bool(_HANGUL.search(t) or _KANA.search(t) or _HAN.search(t) or _LATIN.search(t))


def lang_of(text):
    """문장 전체의 주 언어: 'ko' / 'ja' / 'en' (받아쓰기 채점·감정 데이터 분류에 쓴다)"""
    n = {'ko': len(_HANGUL.findall(text)), 'ja': len(_KANA.findall(text)) + len(_HAN.findall(text)),
         'en': len(_LATIN.findall(text)) / 3}
    return max(n, key=n.get) if any(n.values()) else 'ko'


def _script(ch):
    if _HANGUL.match(ch):
        return 'ko'
    if _KANA.match(ch) or _HAN.match(ch) or ch == 'ー':
        return 'ja'
    if _LATIN.match(ch):
        return 'en'
    return None                                          # 숫자·문장부호·띄어쓰기: 앞 조각에 붙는다


def _runs(text):
    out, cur, lang = [], '', None
    for ch in text:
        s = _script(ch)
        if s and lang and s != lang:
            out.append((lang, cur)); cur, lang = '', None
        if s:
            lang = s
        cur += ch
    if cur:
        if lang is None and out:
            out[-1] = (out[-1][0], out[-1][1] + cur)
        else:
            out.append((lang or 'ko', cur))
    return out


def _end_type(t):
    m = re.findall(r'[.?!。？！]', t)
    return {'?': 1, '？': 1, '!': 2, '！': 2}.get(m[-1], 0) if m else 0


def _ja(text):
    import pyopenjtalk
    end = _end_type(text)
    ph = [p for p in pyopenjtalk.g2p(text).split() if p != 'sil']
    phrases, cur = [], []
    for p in ph:
        if p == 'pau':
            if cur:
                phrases.append(cur); cur = []
        elif 'J' + p in ID:
            cur.append(p)
    if cur:
        phrases.append(cur)
    tot = max(1, sum(len(x) for x in phrases) - 1)
    ids, pos, st, k = [ID['<ja>']], [(0., 0., end)], [1.], 0
    for pi, phr in enumerate(phrases):
        for i, p in enumerate(phr):
            ids.append(ID['J' + p]); pos.append((i / max(1, len(phr) - 1), k / tot, end)); st.append(1.); k += 1
        b = (',' if pi < len(phrases) - 1 else {1: '?', 2: '!'}.get(end, '.'))
        ids.append(ID[b]); pos.append((1., k / tot, end)); st.append(1.)
    return ids, pos, st


def _en(text):
    global _g2p_en
    if _g2p_en is None:
        from g2p_en import G2p
        _g2p_en = G2p()
    end = _end_type(text)
    toks = _g2p_en(text)
    words, cur, phrases = [], [], []
    for t in toks + [' ']:
        t = t.strip()
        if not t:
            if cur:
                words.append(cur); cur = []
        elif t in ',.?!;:':
            if cur:
                words.append(cur); cur = []
            if words:
                phrases.append((words, t)); words = []
        else:
            sym = 'E' + (t[:-1] + ('0' if t[-1] == '0' else '1') if t[-1].isdigit() else t)
            if sym in ID:
                cur.append(sym)
    if words:
        phrases.append((words, {1: '?', 2: '!'}.get(end, '.')))
    tot = max(1, sum(len(w) for ws, _ in phrases for w in ws) - 1)
    ids, pos, st, k = [ID['<en>']], [(0., 0., end)], [1.], 0
    for ws, punc in phrases:
        for w in ws:
            for i, s in enumerate(w):
                ids.append(ID[s]); pos.append((i / max(1, len(w) - 1), k / tot, end)); st.append(1.); k += 1
        b = punc if punc in BOUND else ','
        ids.append(ID[b]); pos.append((1., k / tot, end)); st.append(1.)
    return ids, pos, st


def _seq(text):
    """한국어만 있으면 예전과 똑같이. 일본어·영어가 섞이면 언어별 조각으로 나눠 잇는다(조각마다 <ja>/<en> 표시)."""
    if not (_KANA.search(text) or _HAN.search(text) or _LATIN.search(text)):
        return _to_ids_one(text)
    runs = [(l, t) for l, t in _runs(text) if _has_word(t)]
    if len(runs) == 1 and runs[0][0] == 'ko':
        return _to_ids_one(runs[0][1])
    ids, pos, st = [ID['<bos>']], [], [1.]
    end = _end_type(text)
    for l, t in runs:
        a, b, c = _to_ids_one(t) if l == 'ko' else _ja(t) if l == 'ja' else _en(t)
        if l == 'ko':
            a, b, c = a[1:-1], b[1:-1], c[1:-1]
        if (l, t) != runs[-1] and a and SYMS[a[-1]] in '.?!' and not re.search(r'[.?!。？！]\s*$', t):
            a = a[:-1] + [ID['_']]                       # 문장이 이어지는 조각 끝: 마침표 대신 띄어쓰기 경계
        ids += a; pos += [(x, y, end) for x, y, _ in b]; st += c
    pos = [(0., 0., end)] + pos
    ids.append(ID['<eos>']); pos.append((1., 1., end)); st.append(1.)
    return ids, pos, st


if __name__ == '__main__':
    for t in ['안녕하세요, 만나서 반가워요.', '국물이 정말 맛있어요?', '꽃잎']:
        i, _ = to_ids(t)
        print(t, ' '.join(SYMS[x] for x in i))


# ── 자연스러운 표기 → 비언어 표기 (학습 데이터 표시와 합성 입력에 똑같이 쓴다) ─────────────────
_NV_AUTO = [
    (re.compile(r'(?<![가-힣])(?:ㅋ{2,}|하하+|아하하+|크크+)(?![가-힣])'), ' [웃음] '),
    (re.compile(r'(?<![가-힣])(?:킥킥+|키득+|큭큭+|히히+|흐흐+|헤헤+|ㅎ{2,})(?![가-힣])'), ' [킥킥] '),
    (re.compile(r'(?<![가-힣])(?:하아+|후우+|휴우*|에휴+|어휴+)(?=[\s,.?!…~]|$)'), ' [한숨] '),
    (re.compile(r'(?<![가-힣])(?:음+|흠+|으음+)(?=[\s,.?!…~]|$)'), ' [음] '),
]


def nv_auto(text):
    """'ㅋㅋ'·'히히'·'하아'·'음…' 같은 표기를 [웃음]·[킥킥]·[한숨]·[음] 으로. 비언어 기호를 배운 세대에서만 쓴다."""
    for rx, rep in _NV_AUTO:
        text = rx.sub(rep, text)
    text = re.sub(r'(\[[^\]]+\])\s*[,.…~]*\s*(?=\1)', '', text)          # 같은 표기 연속은 하나로
    return re.sub(r'\s+', ' ', text).strip()


# ── 긴 글 나누기: 말하는 법 모델은 13초(1,100프레임) 안쪽 문장으로만 배웠다 → 그보다 길면 뒤로 갈수록 무너진다 ──
_SENT_END = re.compile(r'(?<=[.?!~…ㅠㅜ])\s+|(?<=[.?!])(?=[^\s.?!~…])')


def split_long(text, max_chars=32):
    """→ [(조각, 뒤 쉼 초)]. 문장 끝(. ? ! ~ … ㅠ)에서 먼저 나누고, 그래도 길면 쉼표·띄어쓰기에서 나눈다.
       한국어 1글자 ≈ 0.2~0.25초 → 32글자 ≈ 7~8초로 학습 범위 안."""
    out = []
    for s in [x.strip() for x in _SENT_END.split(text) if x and x.strip()]:
        end = 0.38 if re.search(r'[.?!ㅠㅜ…]$', s) else 0.28
        while len(re.sub(r'[^가-힣A-Za-z0-9]', '', s)) > max_chars:
            cut = None
            for sep in (',', ' '):
                idx = [m.start() for m in re.finditer(re.escape(sep), s)]
                good = [i for i in idx if 6 <= len(re.sub(r'[^가-힣A-Za-z0-9]', '', s[:i])) <= max_chars]
                if good:
                    cut = good[-1]; break
            if cut is None:
                break
            out.append((s[:cut + 1].strip(' '), 0.22 if s[cut] == ',' else 0.12))
            s = s[cut + 1:].strip()
        if s:
            out.append((s, end))
    return out
