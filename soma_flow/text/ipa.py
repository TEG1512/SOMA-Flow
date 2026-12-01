"""다국어 입력부: 모든 언어 → IPA 소리 단위 + 조음 특징 벡터.

목표: 학습하지 않은 언어도 '아는 소리의 조음 특징 조합'으로 발음한다.
  - 기호 번호(id)가 아니라 특징 벡터로 소리를 나타낸다 → 처음 보는 소리도 가까운 소리에서 짐작 가능.
  - 한·일·영은 소마의 기존 발음 규칙(soma_flow.text.korean: 연음·비음화, pyopenjtalk, g2p_en) 결과를 IPA 로 옮긴다(더 정확).
  - 그 밖의 언어는 espeak-ng(140개 언어) IPA.

토큰 = dict(ipa, feat(np.float32[FEAT_DIM]), kind, pos(3), stretch, lang)
특징 벡터 구성 (FEAT_DIM = 24 + 8 + 7 + 3 + 6 = 48)
  [0:24]  panphon 조음 특징 (+1/0/-1)
  [24:32] 보조 표시: 기식 ʰ, 된소리 ͈, 불파 ̚, 장음 ː, 비음화 ̃, 구개음화 ʲ, 파찰(묶음 ͡), 성절 ̩
  [32:39] 성조 one-hot: 없음, 1(높음/평), 2(오름), 3(낮음/굴곡), 4(내림), 5(경성), 6(기타)
  [39:42] 강세 one-hot: 없음, 주강세 ˈ, 부강세 ˌ
  [42:48] 특수: 띄어쓰기 _, 쉼 ,, 마침 ., 물음 ?, 느낌 !, 웃음/비언어 <laugh>
사용: from soma_flow.text.ipa import tokens; tokens("Bonjour, je suis Soma.", lang="fr-fr")
"""
import os
import re
import unicodedata

import numpy as np

FEAT_DIM = 48
_N_PAN = 24
AUX = {"ʰ": 0, "͈": 1, "̚": 2, "ː": 3, "̃": 4, "ʲ": 5, "͡": 6, "̩": 7}
BOUND = {"_": 0, ",": 1, ".": 2, "?": 3, "!": 4, "<laugh>": 5}
KIND_BOUND, KIND_ONSET, KIND_GLIDE, KIND_VOWEL, KIND_CODA = 0, 1, 2, 3, 4

# ── 소마 기존 기호 → IPA ───────────────────────────────────────────
KO_ONSET = {"ㄱ": "k", "ㄲ": "k͈", "ㄴ": "n", "ㄷ": "t", "ㄸ": "t͈", "ㄹ": "ɾ", "ㅁ": "m", "ㅂ": "p", "ㅃ": "p͈",
            "ㅅ": "s", "ㅆ": "s͈", "ㅈ": "t͡ɕ", "ㅉ": "t͡ɕ͈", "ㅊ": "t͡ɕʰ", "ㅋ": "kʰ", "ㅌ": "tʰ", "ㅍ": "pʰ",
            "ㅎ": "h", "ㄹㄹ": "l"}
KO_VOWEL = {"a": "a", "eo": "ʌ", "o": "o", "u": "u", "eu": "ɯ", "i": "i", "e": "e"}
KO_CODA = {"ㄱ": "k̚", "ㄴ": "n", "ㄷ": "t̚", "ㄹ": "l", "ㅁ": "m", "ㅂ": "p̚", "ㅇ": "ŋ"}
JA = {"a": "a", "i": "i", "u": "ɯ", "e": "e", "o": "o", "A": "ḁ", "I": "i̥", "U": "ɯ̥", "E": "e̥", "O": "o̥",
      "N": "ɴ", "cl": "ʔ", "k": "k", "ky": "kʲ", "g": "ɡ", "gy": "ɡʲ", "s": "s", "sh": "ɕ", "z": "z", "j": "d͡ʑ",
      "t": "t", "ts": "t͡s", "ch": "t͡ɕ", "ty": "tʲ", "d": "d", "dy": "dʲ", "n": "n", "ny": "ɲ", "h": "h",
      "hy": "ç", "f": "ɸ", "b": "b", "by": "bʲ", "p": "p", "py": "pʲ", "m": "m", "my": "mʲ", "r": "ɾ",
      "ry": "ɾʲ", "w": "ɰ", "y": "j", "v": "v"}
EN = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "a͡ʊ", "AY": "a͡ɪ", "EH": "ɛ", "ER": "ɝ", "EY": "e͡ɪ",
      "IH": "ɪ", "IY": "i", "OW": "o͡ʊ", "OY": "ɔ͡ɪ", "UH": "ʊ", "UW": "u", "B": "b", "CH": "t͡ʃ", "D": "d",
      "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "d͡ʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ",
      "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z",
      "ZH": "ʒ"}


def sym_to_ipa(sym):
    """soma_flow.text.korean.SYMS 기호 → (ipa, 강세). 특수 기호는 그대로."""
    if sym in BOUND or sym in ("<pad>", "<bos>", "<eos>", "<ja>", "<en>"):
        return sym, 0
    if sym in ("j", "w", "ɰ"):
        return sym, 0
    h, r = sym[0], sym[1:]
    if h == "O" and r in KO_ONSET:
        return KO_ONSET[r], 0
    if h == "V" and r in KO_VOWEL:
        return KO_VOWEL[r], 0
    if h == "C" and r in KO_CODA:
        return KO_CODA[r], 0
    if h == "J" and r in JA:
        return JA[r], 0
    if h == "E":
        if r[-1:] in ("0", "1") and r[:-1] in EN:
            return EN[r[:-1]], (1 if r[-1] == "1" else 0)
        if r in EN:
            return EN[r], 0
    return sym, 0


# ── 조음 특징 ───────────────────────────────────────────────────
_ft = None
_cache = {}


def _table():
    global _ft
    if _ft is None:
        import panphon
        _ft = panphon.FeatureTable()
    return _ft


def _base_vec(ch):
    ft = _table()
    v = ft.word_to_vector_list(ch, numeric=True)
    if v:
        return np.asarray(v[0], np.float32)
    # 모르는 글자: 유니코드 분해 후 기본 글자로 다시
    b = unicodedata.normalize("NFD", ch)[0]
    v = ft.word_to_vector_list(b, numeric=True) if b != ch else None
    return np.asarray(v[0], np.float32) if v else np.zeros(_N_PAN, np.float32)


def seg_feat(seg, tone=0, stress=0):
    """IPA 소리 단위 하나 → 특징 벡터(48)."""
    key = (seg, tone, stress)
    if key in _cache:
        return _cache[key]
    f = np.zeros(FEAT_DIM, np.float32)
    if seg in BOUND:
        f[42 + BOUND[seg]] = 1
        _cache[key] = f
        return f
    bases = [c for c in seg if not unicodedata.combining(c) and c not in AUX and c not in "ˈˌ"]
    if bases:
        vs = [_base_vec(c) for c in bases]
        # 이중모음·파찰음: 앞 글자 특징을 바탕으로, 뒤 글자로 이동하는 성질은 평균으로 반영
        f[:_N_PAN] = vs[0] if len(vs) == 1 else 0.6 * vs[0] + 0.4 * vs[-1]
    for c in seg:
        if c in AUX:
            f[24 + AUX[c]] = 1
    if "̥" in seg:                      # 무성화(일본어 무성 모음): 유성 특징 끔
        f[:_N_PAN] = f[:_N_PAN]
        f[24 + 2] = max(f[24 + 2], 0.5)
    f[32 + min(int(tone), 6)] = 1
    f[39 + min(int(stress), 2)] = 1
    _cache[key] = f
    return f


def kind_of(seg, feat):
    if seg in BOUND or seg.startswith("<"):
        return KIND_BOUND
    syl, cons = feat[0], feat[1]               # panphon: syl, son, cons, ...
    if syl > 0:
        return KIND_VOWEL
    if seg in ("j", "w", "ɰ", "ɥ"):
        return KIND_GLIDE
    return KIND_ONSET


# ── espeak-ng (그 밖의 언어) ─────────────────────────────────────
_backends = {}
_TONE_RE = re.compile(r"[1-6]|[˥˦˧˨˩]+")
_TH_ASP = {"kh": "kʰ", "ph": "pʰ", "th": "tʰ", "ch": "t͡ɕʰ", "c": "t͡ɕ"}


def _thai_ipa(text):
    """태국어 → IPA (PyThaiNLP thaig2p_v2: 성조 기호 포함). 낱말 사이는 띄어쓰기."""
    from pythainlp.tokenize import word_tokenize
    from pythainlp.transliterate import transliterate
    out = []
    for w in word_tokenize(text, keep_whitespace=False):
        if not re.search(r"[฀-๿]", w):
            out.append(w); continue
        units = transliterate(w, engine="thaig2p_v2").split()
        out.append("".join(_TH_ASP.get(u, u) for u in units if u != "."))
    return " ".join(out)
_IPA_TONE = {"˥": 1, "˦": 1, "˧": 6, "˦˥": 1, "˥˥": 1, "˧˧": 6, "˩˩˦": 2, "˧˥": 2, "˨": 3, "˩": 3, "˧˥": 2, "˨˦": 2, "˩˦": 2, "˥˩": 4, "˨˩": 3, "˧˩": 3,
             "˨˩˦": 3, "˩˩": 3}


FALLBACK = {"xh": "zu", "zu": "sw", "fr": "fr-fr", "pt": "pt-br"}       # espeak 에 없는 언어 → 가까운 언어 (없으면 에스페란토: 글자대로 읽기)


def _espeak(lang):
    if lang not in _backends:
        from phonemizer.backend import EspeakBackend as _EB
        try:
            _ok = _EB.is_supported_language(lang) if hasattr(_EB, "is_supported_language") else True
        except Exception:
            _ok = True
        if not _ok:
            nxt = FALLBACK.get(lang, "eo")
            _backends[lang] = _espeak(nxt) if nxt != lang else None
            return _backends[lang]
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        os.environ.setdefault("ESPEAK_DATA_PATH", espeakng_loader.get_data_path())
        from phonemizer.backend import EspeakBackend
        try:
            _backends[lang] = EspeakBackend(lang, preserve_punctuation=True, with_stress=True, tie=True,
                                            language_switch="remove-flags")
        except RuntimeError:                         # 'fr' 처럼 espeak 이름이 다른 언어 → 별칭(fr-fr), 없으면 에스페란토
            nxt = FALLBACK.get(lang, "eo")
            _backends[lang] = _espeak(nxt) if nxt != lang else None
    return _backends[lang]


def split_ipa(s):
    """IPA 문자열 → [(소리 단위, 성조, 강세)] + 경계. 묶음표 ͡ 로 이어진 글자와 결합 부호는 한 단위."""
    out, i, stress = [], 0, 0
    s = s.replace("-", "")
    while i < len(s):
        c = s[i]
        if c == " ":
            out.append(("_", 0, 0)); i += 1; continue
        if c == "." and i + 1 < len(s) and s[i + 1] not in " ":
            i += 1; continue                    # espeak 음절 구분점(중국어 등) — 경계 아님
        if c in ",.?!;:¿¡":
            out.append(({";": ",", ":": ",", "¿": None, "¡": None}.get(c, c), 0, 0)); i += 1; continue
        if c == "ˈ":
            stress = 1; i += 1; continue
        if c == "ˌ":
            stress = 2; i += 1; continue
        m = _TONE_RE.match(s, i)
        if m:                                   # 성조는 앞 모음(음절)에 붙인다
            t = m.group(0)
            tone = int(t) if t.isdigit() else _IPA_TONE.get(t, 6)
            for k in range(len(out) - 1, -1, -1):
                if out[k][0] not in BOUND and out[k][0] is not None:
                    seg = out[k][0]
                    out[k] = (seg, tone, out[k][2])
                    if kind_of(seg, seg_feat(seg)) == KIND_VOWEL:
                        break
            i = m.end(); continue
        seg = c; i += 1
        while i < len(s) and (unicodedata.combining(s[i]) or s[i] in AUX or s[i] == "͡"):
            if s[i] == "͡" and i + 1 < len(s):
                seg += s[i] + s[i + 1]; i += 2
            else:
                seg += s[i]; i += 1
        out.append((seg, 0, stress if kind_of(seg, seg_feat(seg)) == KIND_VOWEL else 0))
        if kind_of(seg, seg_feat(seg)) == KIND_VOWEL:
            stress = 0
    return [o for o in out if o[0]]


def _end_type(t):
    m = re.findall(r"[.?!。？！]", t)
    return {"?": 1, "？": 1, "!": 2, "！": 2}.get(m[-1], 0) if m else 0


# ── 언어 판별 ───────────────────────────────────────────────────
_SCRIPTS = [(re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣ]"), "ko"), (re.compile(r"[぀-ヿ]"), "ja"),
            (re.compile(r"[一-鿿]"), "cmn"), (re.compile(r"[฀-๿]"), "th"),
            (re.compile(r"[Ѐ-ӿ]"), "ru"), (re.compile(r"[؀-ۿ]"), "ar"),
            (re.compile(r"[ऀ-ॿ]"), "hi"), (re.compile(r"[֐-׿]"), "he"),
            (re.compile(r"[Ͱ-Ͽ]"), "el")]
_VI = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.I)


def guess_lang(text):
    if re.search(r"[぀-ヿ]", text):
        return "ja"
    for rx, l in _SCRIPTS:
        if rx.search(text):
            return l
    if _VI.search(text):
        return "vi"
    return "en"


# ── 공개 함수 ───────────────────────────────────────────────────
def tokens(text, lang=None, ipa=None):
    """문장 → 토큰 목록. lang: None 이면 글자로 짐작. 한국어·일본어·영어는 소마 기존 규칙, 그 밖은 espeak-ng."""
    lang = lang or guess_lang(text)
    if lang in ("ko", "ja", "en", "en-us", "mixed"):
        from soma_flow.text.korean import SYMS, to_ids_ex
        ids, pos, st = to_ids_ex(text)
        out = []
        for i, p, s in zip(ids, pos, st):
            sym = SYMS[i]
            if sym in ("<pad>",):
                continue
            ipa, stress = sym_to_ipa(sym)
            if sym in ("<bos>", "<eos>", "<ja>", "<en>"):
                f = np.zeros(FEAT_DIM, np.float32); kind = KIND_BOUND
            else:
                f = seg_feat(ipa, 0, stress)
                kind = KIND_CODA if sym.startswith("C") else kind_of(ipa, f)
            out.append(dict(ipa=ipa, feat=f, kind=kind, pos=tuple(p), stretch=float(s), lang=lang))
        return out
    end = _end_type(text)
    if ipa is None:                              # ipa 를 주면(예: GTSinger 라벨 음소) 발음 변환을 건너뛴다
        ipa = _thai_ipa(text) if lang == "th" else _espeak(lang).phonemize([text], strip=True)[0]
    segs = split_ipa(ipa)
    if not segs or segs[-1][0] not in (".", "?", "!"):
        segs.append(({1: "?", 2: "!"}.get(end, "."), 0, 0))
    # 위치 단서: (단어 안 위치, 문장 안 위치, 문장 끝 종류) — 기존 pos 와 같은 뜻
    n = max(1, len(segs) - 1)
    words, cur = [], []
    for k, s in enumerate(segs):
        cur.append(k)
        if s[0] in BOUND:
            words.append(cur); cur = []
    if cur:
        words.append(cur)
    out = [dict(ipa="<bos>", feat=np.zeros(FEAT_DIM, np.float32), kind=KIND_BOUND, pos=(0., 0., end),
                stretch=1., lang=lang)]
    for w in words:
        for j, k in enumerate(w):
            seg, tone, stress = segs[k]
            f = seg_feat(seg, tone, stress)
            out.append(dict(ipa=seg, feat=f, kind=kind_of(seg, f), pos=(j / max(1, len(w) - 1), k / n, end),
                            stretch=1., lang=lang))
    out.append(dict(ipa="<eos>", feat=np.zeros(FEAT_DIM, np.float32), kind=KIND_BOUND, pos=(1., 1., end),
                    stretch=1., lang=lang))
    return out


def coverage(toks):
    """panphon 이 모르는(특징이 전부 0인) 소리 비율 — 품질 점검용"""
    segs = [t for t in toks if t["kind"] != KIND_BOUND]
    unk = [t["ipa"] for t in segs if not np.any(t["feat"][:_N_PAN])]
    return 1 - len(unk) / max(1, len(segs)), sorted(set(unk))


if __name__ == "__main__":
    tests = [("하나, 둘, 셋!", None), ("Hello, nice to meet you.", None), ("こんにちは、元気ですか？", None),
             ("你好，很高兴认识你。", None), ("Bonjour, je suis Soma.", "fr-fr"), ("Hola, ¿cómo estás?", "es"),
             ("Привет, как дела?", None), ("Xin chào bạn, hôm nay thế nào?", None), ("สวัสดีครับ วันนี้อากาศดีมาก", None),
             ("नमस्ते, आप कैसे हैं?", None), ("Guten Morgen!", "de"), ("Molo, unjani?", "xh")]
    for t, l in tests:
        try:
            tk = tokens(t, l)
            cov, unk = coverage(tk)
            tones = sorted({int(np.argmax(x["feat"][32:39])) for x in tk if x["kind"] != KIND_BOUND})
            print(f"{(l or guess_lang(t)):6} cov={cov:.2f} tones={tones} unk={unk[:6]} | " +
                  " ".join(x["ipa"] for x in tk[1:-1])[:110])
        except Exception as e:
            print(t, "ERR", repr(e)[:200])
