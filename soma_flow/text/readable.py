"""한국어만 배운 세대가 읽을 수 있게: 영어 낱말·기호 → 한글 소리.

  "GPT 5 나왔대, 100% 진짜야? LOL" → "지피티 5 나왔대, 100퍼센트 진짜야? 롤"   (숫자는 soma_flow.text.korean.numbers 가 이어서 읽는다)
  1) 자주 쓰는 말·줄임말은 사전(WORDS)  2) 대문자 줄임말·모음 없는 낱말은 글자 이름(지피티)
  3) 나머지는 g2p_en 발음(ARPAbet) → 외래어 표기법에 가까운 한글(stream → 스트림)
영어를 실제로 배운 세대(v5, langs 에 "en")에서는 쓰지 않는다 — Voice 가 세대를 보고 정한다.
학습 전처리(soma_flow.text.korean)는 건드리지 않는다. 합성할 때만 쓴다.
사용: python -m soma_flow.text.readable "문장" """
import re

WORDS = {
    "gpt": "지피티", "ai": "에이아이", "pc": "피씨", "tv": "티비", "obs": "오비에스", "vr": "브이알", "ar": "에이알",
    "fps": "에프피에스", "rpg": "알피지", "dm": "디엠", "ui": "유아이", "pd": "피디", "mc": "엠씨", "npc": "엔피씨",
    "hp": "에이치피", "mp": "엠피", "dlc": "디엘씨", "mvp": "엠브이피", "asmr": "에이에스엠알", "bgm": "비지엠",
    "ost": "오에스티", "pvp": "피브이피", "gg": "지지", "lol": "롤", "ok": "오케이", "okay": "오케이", "tts": "티티에스",
    "llm": "엘엘엠", "cpu": "씨피유", "gpu": "지피유", "usb": "유에스비", "sns": "에스엔에스", "qna": "큐앤에이",
    "youtube": "유튜브", "twitch": "트위치", "chzzk": "치지직", "discord": "디스코드", "minecraft": "마인크래프트",
    "vtuber": "버튜버", "soma": "소마", "luna": "루나", "google": "구글", "steam": "스팀", "nintendo": "닌텐도",
    "wow": "와우", "no": "노", "yes": "예스", "hi": "하이", "hello": "헬로", "bye": "바이", "nice": "나이스",
    "good": "굿", "game": "게임", "chat": "채팅", "live": "라이브", "level": "레벨", "item": "아이템", "boss": "보스",
    "team": "팀", "the": "더", "a": "어", "i": "아이", "vs": "브이에스", "ver": "버전", "lv": "레벨", "x": "엑스",
}
LETTER = dict(a="에이", b="비", c="씨", d="디", e="이", f="에프", g="지", h="에이치", i="아이", j="제이", k="케이", l="엘", m="엠",
              n="엔", o="오", p="피", q="큐", r="알", s="에스", t="티", u="유", v="브이", w="더블유", x="엑스", y="와이", z="지")
UNIT = {"km": "킬로미터", "kg": "킬로그램", "cm": "센티미터", "mm": "밀리미터", "ml": "밀리리터", "gb": "기가", "mb": "메가",
        "tb": "테라", "fps": "프레임", "ms": "밀리초", "hz": "헤르츠", "px": "픽셀"}
SYMBOL = {"%": "퍼센트", "&": " 앤 ", "+": " 플러스 ", "@": " 골뱅이 ", "℃": "도", "°": "도", "$": " 달러 ", "₩": " 원 ", "=": " 는 "}

_ON = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_V = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_CO = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
VOW = {"AA": "ㅏ", "AE": "ㅐ", "AH": "ㅓ", "AO": "ㅗ", "AW": "ㅏㅜ", "AY": "ㅏㅣ", "EH": "ㅔ", "ER": "ㅓ", "EY": "ㅔㅣ", "IH": "ㅣ",
       "IY": "ㅣ", "OW": "ㅗ", "OY": "ㅗㅣ", "UH": "ㅜ", "UW": "ㅜ"}
LAX = {"AA", "AE", "AH", "AO", "AW", "EH", "IH", "UH"}          # 짧은 모음 뒤 p·t·k 는 받침(cat → 캣), 그 밖에는 '으'(week → 위크)
YV = {"ㅏ": "ㅑ", "ㅐ": "ㅒ", "ㅓ": "ㅕ", "ㅔ": "ㅖ", "ㅗ": "ㅛ", "ㅜ": "ㅠ", "ㅣ": "ㅣ"}
WV = {"ㅏ": "ㅘ", "ㅐ": "ㅙ", "ㅓ": "ㅝ", "ㅔ": "ㅞ", "ㅣ": "ㅟ", "ㅗ": "ㅝ", "ㅜ": "ㅜ"}
ONS = {"B": "ㅂ", "CH": "ㅊ", "D": "ㄷ", "DH": "ㄷ", "F": "ㅍ", "G": "ㄱ", "HH": "ㅎ", "JH": "ㅈ", "K": "ㅋ", "L": "ㄹ", "M": "ㅁ",
       "N": "ㄴ", "NG": "ㅇ", "P": "ㅍ", "R": "ㄹ", "S": "ㅅ", "SH": "ㅅ", "T": "ㅌ", "TH": "ㅅ", "V": "ㅂ", "Z": "ㅈ", "ZH": "ㅈ",
       "Y": "ㅇ", "W": "ㅇ"}
CODA = {"M": "ㅁ", "N": "ㄴ", "NG": "ㅇ", "L": "ㄹ"}
STOP = {"P": "ㅂ", "T": "ㅅ", "K": "ㄱ"}
_g2p = None


def _compose(on, v, co=""):
    return chr(0xAC00 + (_ON.index(on) * 21 + _V.index(v)) * 28 + _CO.index(co))


def spell(word):
    return "".join(LETTER.get(c, "") for c in word.lower())


def arpabet_to_hangul(ph):
    """ARPAbet 음소 목록 → 한글. 음절 = [초성, 중성, 종성, 짧은 모음인가]"""
    ph = [re.sub(r"\d", "", p) for p in ph if re.sub(r"\d", "", p) in VOW or re.sub(r"\d", "", p) in ONS]
    syl, i, n = [], 0, len(ph)
    isv = lambda k: k < n and ph[k] in VOW

    def add_vowel(on, base, glide=None):
        js = list(VOW[base])
        if glide == "Y":
            js[0] = YV.get(js[0], js[0])
        elif glide == "W":
            js[0] = WV.get(js[0], js[0])
        syl.append([on, js[0], "", base in LAX])
        for j in js[1:]:
            syl.append(["ㅇ", j, "", base in LAX])

    while i < n:
        p = ph[i]
        if p in VOW:
            add_vowel("ㅇ", p); i += 1
            continue
        open_prev = bool(syl) and not syl[-1][2]
        if p in ("Y", "W") and isv(i + 1):
            add_vowel("ㅇ", ph[i + 1], p); i += 2
            continue
        glide = ph[i + 1] if i + 1 < n and ph[i + 1] in ("Y", "W") and isv(i + 2) else None
        if isv(i + 1) or glide:
            if p == "L" and open_prev:
                syl[-1][2] = "ㄹ"                       # 모음 사이·자음 뒤 l 은 ㄹㄹ (play → 플레이, hello → 헬로)
            if p == "NG" and open_prev:
                syl[-1][2] = "ㅇ"
            vb = ph[i + 2] if glide else ph[i + 1]
            add_vowel(ONS[p], vb, glide or ("Y" if p == "SH" else None))
            i += 3 if glide else 2
            continue
        nxt = ph[i + 1] if i + 1 < n else None           # 여기부터: 뒤에 모음이 없는 자음
        if p in CODA and open_prev:
            syl[-1][2] = CODA[p]
        elif p == "R" and syl:
            pass                                         # 모음 뒤 r 은 소리 내지 않는다(star → 스타)
        elif p in STOP and open_prev and syl[-1][3] and nxt not in ("L", "R", "M", "N"):
            syl[-1][2] = STOP[p]
        elif p in ("SH", "CH", "JH", "ZH"):
            syl.append([ONS[p], "ㅣ", "", False])
        elif p == "NG":
            pass
        elif p not in ("Y", "W"):
            syl.append([ONS[p], "ㅡ", "", False])
        i += 1
    return "".join(_compose(a, b, c) for a, b, c, _ in syl)


def word_to_hangul(w):
    global _g2p
    lw = w.lower()
    if lw in WORDS:
        return WORDS[lw]
    if (w.isupper() and len(w) <= 5) or not re.search(r"[aeiouy]", lw) or len(w) == 1:
        return spell(w)
    try:
        if _g2p is None:
            from g2p_en import G2p
            _g2p = G2p()
        out = arpabet_to_hangul([p for p in _g2p(lw) if p.strip()])
        return out or spell(w)
    except Exception:
        return spell(w)


def to_hangul(text):
    """영어 낱말·기호를 한글 소리로. 한글·숫자·문장부호는 그대로 둔다."""
    if not re.search(r"[A-Za-z%&+@℃°$₩=]", text):
        return text
    t = re.sub(r"(\d)\s*(" + "|".join(UNIT) + r")\b", lambda m: m.group(1) + UNIT[m.group(2).lower()], text, flags=re.I)
    t = re.sub(r"[%&+@℃°$₩=]", lambda m: SYMBOL[m.group(0)], t)
    t = re.sub(r"[A-Za-z]+(?:'[A-Za-z]+)?", lambda m: word_to_hangul(m.group(0).replace("'", "")), t)
    return re.sub(r"\s+", " ", t).strip()


if __name__ == "__main__":
    import sys
    for s in sys.argv[1:] or ["GPT 5 나왔대, 100% 진짜야? LOL", "stream 시작! play hello world nice game chat week cat night amazing",
                               "OBS 켜고 Minecraft 할까? 3km 달렸어", "Thank you so much, everyone!"]:
        print(s, "→", to_hangul(s))
