"""한글 → 실제 발음(표준 발음 규칙의 주요 부분) → 음절 단위 음소열.
speech.js 의 규칙을 그대로 옮기고 확장했다: 연음, ㅎ탈락, 구개음화, 격음화, 비음화, 유음화, 경음화, ㄴ첨가."""
import re

CHO = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'
JUNG = ['a', 'e', 'i>a', 'i>e', 'eo', 'e', 'i>eo', 'i>e', 'o', 'o>a', 'o>e', 'o>e', 'i>o', 'u', 'u>eo', 'u>e', 'u>i', 'i>u', 'eu', 'eu>i', 'i']
JONG = ['', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ']
DBL = {'ㄳ': ('ㄱ', 'ㅅ'), 'ㄵ': ('ㄴ', 'ㅈ'), 'ㄶ': ('ㄴ', 'ㅎ'), 'ㄺ': ('ㄹ', 'ㄱ'), 'ㄻ': ('ㄹ', 'ㅁ'), 'ㄼ': ('ㄹ', 'ㅂ'), 'ㄽ': ('ㄹ', 'ㅅ'),
       'ㄾ': ('ㄹ', 'ㅌ'), 'ㄿ': ('ㄹ', 'ㅍ'), 'ㅀ': ('ㄹ', 'ㅎ'), 'ㅄ': ('ㅂ', 'ㅅ')}
REP = {'ㄱ': 'ㄱ', 'ㄲ': 'ㄱ', 'ㅋ': 'ㄱ', 'ㄳ': 'ㄱ', 'ㄺ': 'ㄱ', 'ㄴ': 'ㄴ', 'ㄵ': 'ㄴ', 'ㄶ': 'ㄴ', 'ㄷ': 'ㄷ', 'ㅅ': 'ㄷ', 'ㅆ': 'ㄷ', 'ㅈ': 'ㄷ',
       'ㅊ': 'ㄷ', 'ㅌ': 'ㄷ', 'ㅎ': 'ㄷ', 'ㄹ': 'ㄹ', 'ㄼ': 'ㄹ', 'ㄽ': 'ㄹ', 'ㄾ': 'ㄹ', 'ㅀ': 'ㄹ', 'ㅁ': 'ㅁ', 'ㄻ': 'ㅁ', 'ㅂ': 'ㅂ', 'ㅍ': 'ㅂ',
       'ㄿ': 'ㅂ', 'ㅄ': 'ㅂ', 'ㅇ': 'ㅇ'}
TENSE = {'ㄱ': 'ㄲ', 'ㄷ': 'ㄸ', 'ㅂ': 'ㅃ', 'ㅅ': 'ㅆ', 'ㅈ': 'ㅉ'}
ASPC = {'ㄱ': 'ㅋ', 'ㄷ': 'ㅌ', 'ㅂ': 'ㅍ', 'ㅈ': 'ㅊ'}
NAS = {'ㄱ': 'ㅇ', 'ㄷ': 'ㄴ', 'ㅂ': 'ㅁ'}
NIEUN = set('잎일입엿윷약역염열연여엽얘욕융')


def tokenize(text):
    out = []
    for ch in text:
        c = ord(ch) - 0xAC00
        if 0 <= c < 11172:
            out.append({'ch': ch, 'cho': CHO[c // 588], 'ji': (c % 588) // 28, 'jong': JONG[c % 28]})
        elif ch == ' ':
            out.append({'sp': True})
        elif ch in ',.!?~…':
            out.append({'pu': ch})
    return out


def phonology(tk):
    for i, s in enumerate(tk):
        if 'cho' not in s:
            continue
        n, cross = None, False
        for j in range(i + 1, len(tk)):
            if 'pu' in tk[j]:
                break
            if tk[j].get('sp'):
                cross = True                      # 다음 음절이 띄어쓰기 너머(다른 단어)
            if 'cho' in tk[j]:
                n = tk[j]
                break
        j = s['jong']
        if n and j and cross and n['cho'] == 'ㅇ' and n['ch'] not in NIEUN and j not in ('ㅇ',):
            # 단어 경계 연음(표준 발음법 15항): 받침을 대표음으로 바꾼 뒤 넘긴다 — 옷 안[오단], 닭 앞[다갑], 좀 아니[조마니]
            r = REP.get(j, j)
            if r != 'ㅇ':
                n['cho'], j = r, ''
            s['pj'] = j
            continue
        if n and j and n['cho'] == 'ㅇ' and n['ch'] in NIEUN:      # ㄴ첨가
            n['cho'] = 'ㄴ'
        if n and j:
            if n['cho'] == 'ㅇ':                                     # 연음 · ㅎ탈락 · 구개음화
                orig = j
                if j == 'ㅇ':
                    pass
                elif j == 'ㅎ':
                    j = ''
                elif j == 'ㄶ':
                    j, n['cho'] = '', 'ㄴ'
                elif j == 'ㅀ':
                    j, n['cho'] = '', 'ㄹ'
                elif j in DBL:
                    n['cho'], j = DBL[j][1], DBL[j][0]
                else:
                    n['cho'], j = j, ''
                if orig in ('ㄷ', 'ㅌ', 'ㄾ') and n['ji'] == 20:
                    n['cho'] = {'ㄷ': 'ㅈ', 'ㅌ': 'ㅊ'}.get(n['cho'], n['cho'])
            elif n['cho'] == 'ㅎ':                                   # 격음화
                last = DBL[j][1] if j in DBL else j
                first = DBL[j][0] if j in DBL else ''
                r = REP.get(last, last)
                if last == 'ㅈ':
                    n['cho'], j = 'ㅊ', first
                elif r in ('ㄱ', 'ㄷ', 'ㅂ'):
                    n['cho'], j = ASPC[r], first
            elif j in ('ㅎ', 'ㄶ', 'ㅀ'):
                keep = '' if j == 'ㅎ' else DBL[j][0]
                if n['cho'] in ASPC:
                    n['cho'], j = ASPC[n['cho']], keep
                elif n['cho'] == 'ㅅ':
                    n['cho'], j = 'ㅆ', keep
                elif n['cho'] == 'ㄴ':
                    j = 'ㄹ' if j == 'ㅀ' else 'ㄴ'
                else:
                    j = keep
        j = REP.get(j, j) if j else ''
        if n and j:
            if j in NAS and n['cho'] in ('ㄴ', 'ㅁ'):
                j = NAS[j]
            elif n['cho'] == 'ㄹ' and j in ('ㅁ', 'ㅇ'):
                n['cho'] = 'ㄴ'
            elif n['cho'] == 'ㄹ' and j in NAS:
                n['cho'], j = 'ㄴ', NAS[j]
            elif j == 'ㄴ' and n['cho'] == 'ㄹ':
                j = 'ㄹ'
            elif j == 'ㄹ' and n['cho'] == 'ㄴ':
                n['cho'] = 'ㄹ'
            elif j in NAS and n['cho'] in TENSE:
                n['cho'] = TENSE[n['cho']]
            if j == 'ㄹ' and n['cho'] == 'ㄹ':
                n['ll'] = True
        s['pj'] = j
    return tk


def pron(tk):
    o = []
    for s in tk:
        if 'cho' in s:
            o.append(chr(0xAC00 + (CHO.index(s['cho']) * 21 + s['ji']) * 28 + JONG.index(s.get('pj', ''))))
        elif s.get('sp'):
            o.append(' ')
        else:
            o.append(s.get('pu', ''))
    return ''.join(o)


def analyze(text):
    """→ (발음 문자열, 강세구 목록). 강세구 = {'syl': [음절...], 'pu': 문장부호}
       음절 = {'ch','onset','vowels','coda','ll'}"""
    tk = phonology(tokenize(text))
    aps, cur = [], []
    for s in tk:
        if 'cho' in s:
            cur.append({'ch': s['ch'], 'onset': s['cho'] if s['cho'] != 'ㅇ' else '', 'vowels': JUNG[s['ji']].split('>'),
                        'coda': s.get('pj', ''), 'll': s.get('ll', False)})
        elif s.get('sp'):
            if cur:
                aps.append({'syl': cur, 'pu': ''})
            cur = []
        elif 'pu' in s:
            if cur:
                aps.append({'syl': cur, 'pu': s['pu']})
            elif aps:
                aps[-1]['pu'] = s['pu']
            cur = []
    if cur:
        aps.append({'syl': cur, 'pu': ''})
    return pron(tk), aps


def clean_for_asr(text):
    return re.sub(r'[^가-힣 ]', '', text).strip()
