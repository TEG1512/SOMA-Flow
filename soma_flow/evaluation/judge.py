"""학습 점검용 귀: UTMOS(사람다움 1~5) + Whisper large-v3-turbo 받아쓰기 → 글자 오류율(CER)."""
import re

import numpy as np
import torch
import torchaudio

_m = {}


def _load(dev):
    if dev not in _m:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(dev).eval()
        n = "openai/whisper-large-v3-turbo"
        # GTX 16xx 는 fp16 Whisper 가 깨져 "!!!!" 만 낸다(실측) → RTX 가 아니면 fp32
        dt = torch.float16 if str(dev).startswith("cuda") and "RTX" in torch.cuda.get_device_name(dev) else torch.float32
        asr = (WhisperProcessor.from_pretrained(n), WhisperForConditionalGeneration.from_pretrained(n, dtype=dt).to(dev).eval())
        _m[dev] = (mos, asr)
    return _m[dev]


_KEEP = re.compile(r"[^가-힣぀-ヿ一-鿿a-z]")


def _lang(t):
    from soma_flow.text.korean import lang_of
    return lang_of(t)


def _cer(ref, hyp):
    """글자 오류율. 한국어·일본어(가나·한자)·영어(소문자) 글자만 비교한다(문장부호·띄어쓰기 무시)."""
    r, h = _KEEP.sub("", (ref or "").lower()), _KEEP.sub("", (hyp or "").lower())
    if not r:
        return 0.0
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
    return min(1.0, d[len(h)] / len(r))


@torch.inference_mode()
def judge(waves, texts, dev="cuda:1", clarity=True):
    """clarity=False 면 또렷함(nll) 계산을 건너뛴다 — 방송 중 재시도 판정은 받아쓰기·사람다움만 쓰므로 그만큼 빨라진다."""
    mos, asr = _load(dev)
    w16 = [torchaudio.functional.resample(torch.from_numpy(np.asarray(w, np.float32)), 44100, 16000) for w in waves]
    ms = [float(mos(w[None].to(dev), 16000)) for w in w16]
    proc, wm = asr
    f = proc.feature_extractor([w.numpy() for w in w16], sampling_rate=16000, return_tensors="pt").input_features.to(dev, wm.dtype)
    langs = [_lang(t) for t in texts]
    heard, nll = [""] * len(texts), [0.0] * len(texts)
    for lg in sorted(set(langs)):                       # 목표 문장의 언어로 받아쓴다(v5: 한·일·영)
        ix = [i for i, l in enumerate(langs) if l == lg]
        fi = f[ix]
        out = []
        for s in range(0, len(ix), 8):                  # 8개씩 — 6GB fp32 카드에서 수십 개를 한 번에 넣으면 인코더 OOM
            out += proc.tokenizer.batch_decode(wm.generate(input_features=fi[s:s + 8], language=lg, task="transcribe", max_new_tokens=128), skip_special_tokens=True)
        for i, o in zip(ix, out):
            heard[i] = o.strip()
        if clarity:
            for i, v in zip(ix, _clarity(proc, wm, fi, [texts[i] for i in ix], lg)):
                nll[i] = v
    return dict(mos=ms, heard=heard, cer=[_cer(t, h) for t, h in zip(texts, heard)], nll=nll)


def _clarity(proc, wm, f, texts, lg="ko"):
    """또렷함: Whisper 가 '목표 문장'을 얼마나 확신하며 듣는가 = 목표 토큰의 평균 음의 로그우도(낮을수록 또렷).
       받아쓰기(CER)는 문맥으로 빈칸을 메워 흐린 발음도 통과시키지만, 이 값은 흐린 발음에서 올라간다."""
    tok = proc.tokenizer
    pre = tok.convert_tokens_to_ids(["<|startoftranscript|>", f"<|{lg}|>", "<|transcribe|>", "<|notimestamps|>"])
    ids = [tok((re.sub(r"[^가-힣 ,.?!]", "", t) if lg == "ko" else t).strip(), add_special_tokens=False).input_ids + [tok.eos_token_id] for t in texts]
    L = max(len(i) for i in ids)
    dec = torch.full((len(ids), len(pre) + L), tok.eos_token_id, dtype=torch.long)
    mask = torch.zeros((len(ids), L), dtype=torch.bool)
    for b, i in enumerate(ids):
        dec[b, :len(pre)] = torch.tensor(pre); dec[b, len(pre):len(pre) + len(i)] = torch.tensor(i); mask[b, :len(i)] = True
    dec, mask = dec.to(f.device), mask.to(f.device)
    lg = wm(input_features=f, decoder_input_ids=dec[:, :-1]).logits.float()
    lp = torch.log_softmax(lg, -1)[:, len(pre) - 1:, :].gather(-1, dec[:, len(pre):].unsqueeze(-1)).squeeze(-1)[:, :L]
    return (-(lp * mask).sum(1) / mask.sum(1)).tolist()
