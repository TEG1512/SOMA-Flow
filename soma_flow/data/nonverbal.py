"""소마의 웃음·숨소리.

웃음 모음집 (build_laughs)
  데이터의 실제 웃음 녹음(애니체·대화체, 기쁨, "하하하," 처럼 문장 첫머리 웃음)에서
  '리듬(정답 정렬)'과 '음높이 곡선(화자 기준 z → 소마 음역)'만 가져오고, 몸 벡터는 소마 것으로 바꿔
  말하는 법 모델 + flow 디코더로 다시 그린다 → 끊어짐·숨 터짐은 사람 웃음, 음색은 소마.
숨 모음집 (build_breaths)
  데이터 녹음의 문장 안 숨 구간(무성, 말소리 대비 -45~-25dB, 175~520ms)을 여러 사람에게서 모은다.
  숨은 음색 정보가 거의 없고, 여러 사람 것을 섞어 무작위로 쓴다.
말하기 (Talker.say)
  "ㅋㅋ", "ㅎㅎ", "하하하", "흐흐" 같은 웃음 표기 → 웃음 모음집에서 골라 그 자리에 넣는다.
  문장 안 쉼(쉼표·마침표 뒤 180ms 이상)과 말 시작 전에 숨을 사람 녹음과 같은 크기로 넣는다.
  말 부분은 Voice.synth_best(여러 번 말해 보고 Whisper 가 정확히 알아듣는 것)로 만든다.
사용: python -m soma_flow.data.nonverbal build [--dev cpu]   ·   python -m soma_flow.data.nonverbal say "문장" """
import argparse
import os
from soma_flow.paths import workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import glob
import json
import os
import random
import re

import numpy as np
import soundfile as sf
import torch
import os

HERE = workdir("speech")
from soma_flow.data.audio_spec import SPEECH_DIR as ROOT
from soma_flow.synthesis.checkpoints import bank as _bank
BANK = _bank()
SR = 44100
LAUGH_RE = re.compile(r"^(아하하+|으흐흐+|하하+|호호+|흐흐+|헤헤+|히히+)\s*[,!.]")
KIND = {"하": "ha", "아": "ha", "호": "ho", "흐": "heu", "으": "heu", "헤": "he", "히": "he"}
DB = 20 / np.log(10)


def _level_db(m):
    """로그 멜(F,128) → 프레임 크기(dB)"""
    return 10 * np.log10(np.exp(2 * m).mean(1) + 1e-12)


def _fade(w, ms=12):
    n = min(len(w) // 2, int(SR * ms / 1000))
    if n > 0:
        r = np.linspace(0, 1, n, dtype=np.float32)
        w = w.copy(); w[:n] *= r; w[-n:] *= r[::-1]
    return w


def _frame_rms(w, ms=10):
    n = int(SR * ms / 1000); k = max(1, len(w) // n)
    return np.sqrt((np.asarray(w[:k * n]).reshape(k, n) ** 2).mean(1) + 1e-12)


BREATH_GAIN = 1.0      # 숨 크기 미세 조정(사람 녹음 쉼 구간 크기에 맞춰 보정)
ROOM_DB = -60.0        # 룸톤 크기(말소리 10ms 크기 최대 대비)


def _room_tone(n, seed=None):
    """조용한 방의 잡음: 저역이 조금 더 큰 분홍빛 잡음(1차 저역 통과), 크기 1(RMS)로 정규화."""
    import scipy.signal as ss
    r = np.random.default_rng(seed)
    x = r.standard_normal(n).astype(np.float32)
    b, a = ss.butter(2, 700 / (SR / 2))
    y = ss.lfilter(b, a, x).astype(np.float32) + .02 * x
    fade = min(n // 2, int(SR * .05))
    if fade:
        r_ = np.linspace(0, 1, fade, dtype=np.float32); y[:fade] *= r_; y[-fade:] *= r_[::-1]
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-9)


def _trim_islands(w, gap_s=0.12, max_island_s=0.3, rel_db=30.0):
    """웃음 클립 앞뒤에 큰 쉼을 두고 떨어진 짧은 소리 조각(원 녹음의 숨·다음 말 첫소리 잔여)을 잘라 낸다.
       예: '하하하 … (0.6초 쉼) … 칙' → '하하하'. 웃음 본체는 건드리지 않는다."""
    n = int(SR * .01); k = len(w) // n
    if k < 10:
        return w
    e = 20 * np.log10(np.sqrt((w[:k * n].reshape(k, n) ** 2).mean(1)) + 1e-9)
    act = np.where(e > e.max() - rel_db)[0]
    if len(act) < 2:
        return w
    chunks, s = [], act[0]
    for a, b in zip(act[:-1], act[1:]):
        if b - a >= gap_s * 100:
            chunks.append((s, a)); s = b
    chunks.append((s, act[-1]))
    while len(chunks) > 1 and (chunks[-1][1] - chunks[-1][0]) / 100 < max_island_s:
        chunks.pop()
    while len(chunks) > 1 and (chunks[0][1] - chunks[0][0]) / 100 < max_island_s:
        chunks.pop(0)
    a, z = chunks[0][0], chunks[-1][1]
    return w[max(0, a - 3) * n:min(k, z + 6) * n]


def _pulses(w):
    import scipy.signal as ss
    n = 441; k = len(w) // n
    if k < 5:
        return 0
    e = np.sqrt((w[:k * n].reshape(k, n) ** 2).mean(1)); e = np.convolve(e, np.ones(3) / 3, "same")
    d = 20 * np.log10(e / (e.max() + 1e-9) + 1e-9)
    return len(ss.find_peaks(d, height=-20, prominence=6, distance=6)[0])


@torch.no_grad()
def _laugh_to_soma(M, P, row, body, bnorm, mnorm, soma_raw, dev):
    from soma_flow.models.flow_mel import LF0_MU, LF0_SD, frame_kinds
    from soma_flow.models.acoustic import NMEL, mas
    from soma_flow.training.legacy_train_v2 import collate
    ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style = collate([row], mnorm, body, bnorm, dev)
    # 1) 정렬: 원래 화자 몸으로(정확하게)
    gh = M.cond(bv, emo, inten, style)
    hh, pad = M.encode(ids, pos, gh)
    mu0 = M.prior(hh).float(); xf = x.float()
    logp = -0.5 * ((xf ** 2).sum(-1)[:, None, :] - 2 * torch.einsum("bnd,btd->bnt", mu0, xf) + (mu0 ** 2).sum(-1)[..., None]) / NMEL
    path = mas(logp, nx, ny)
    dur = path.sum(2).long()
    d = dur.float().clamp(min=1)
    pt = torch.einsum("bnt,bt->bn", path, pz) / d
    et = torch.einsum("bnt,bt->bn", path, xf.mean(-1)) / d
    # 2) 소마 몸으로 다시 그리기(리듬·억양 모양은 사람 웃음 그대로)
    b = ((torch.as_tensor(soma_raw, device=dev) - bnorm[0]) / bnorm[1]).clamp(-2.5, 2.5)[None]
    g = M.cond(b, emo, inten, torch.ones_like(style))                 # 말투는 애니체
    h, pad = M.encode(ids, pos, g)
    hv, _, _ = M.variance(h, pad, g, pt, et)
    xe, fp2, inp = M.expand(hv, dur)
    _, mu = M.decode(xe, fp2, inp, g)
    T = mu.shape[1]
    lf = (pz[:, :T] * float(soma_raw[-1]) + float(soma_raw[-2]) - LF0_MU) / LF0_SD
    f0c = torch.stack([lf, vu[:, :T] * 2 - 1], -1)
    kind = frame_kinds(M, ids, dur, T)
    y = P.mel.sample(mu.float(), xe.float(), g.float(), fp2, kind, inp.float(), f0c.float(), steps=16, temp=0.667)
    m = (y[0].float() * mnorm[1] + mnorm[0]).cpu().numpy()
    # 사람 웃음의 셈여림(프레임별 크기)을 그대로 입힌다: 하·하 사이의 틈과 숨 터짐이 사람처럼 끊어지게.
    # 스펙트럼 모양(음색)은 소마 것 그대로, 프레임 크기만 맞춘다. 두 멜은 같은 정렬이라 프레임이 1:1 로 맞물린다.
    hm = (x[0].float() * mnorm[1] + mnorm[0]).cpu().numpy()[:len(m)]
    gain_db = np.clip(np.convolve(_level_db(hm) - _level_db(m[:len(hm)]), np.ones(2) / 2, "same"), -40, 6)
    m[:len(hm)] += (gain_db / DB)[:, None]
    # 웃음 부분: 첫 경계(쉼표 등) 토큰까지
    from soma_flow.text.korean import KIND as TK
    toks = ids[0].tolist()
    k = next(i for i in range(1, len(toks)) if TK[toks[i]] == 0)
    cs = np.cumsum(dur[0].cpu().numpy())
    a = max(0, int(cs[0]) - 3)
    z = min(len(m), int(cs[k - 1]) + min(7, int(dur[0, k].item())))
    return m, a, z, hm


def warp_mel(m, k):
    """멜(F,128)을 주파수 방향으로 k 배 늘린다 = 공명·음높이를 함께 k 배(몸이 1/k 크기인 것처럼)."""
    import librosa
    from soma_flow.models.vocoder import hparams
    h = hparams()
    f = librosa.mel_frequencies(h.num_mels + 2, fmin=h.fmin, fmax=h.fmax or h.sampling_rate / 2)[1:-1]
    src = f / k
    out = np.empty_like(m)
    for i in range(len(m)):
        out[i] = np.interp(src, f, m[i], left=m[i, 0], right=np.log(1e-5))
    return out


def build_laughs(dev="cpu", n=80):
    from soma_flow.synthesis.infer import soma_body_raw
    from soma_flow.models.acoustic import Speaker2
    from soma_flow.models.flow_mel import FlowPair
    from soma_flow.training.legacy_train_v2 import CK
    from soma_flow.training.legacy_train_flow_v2 import BASE
    from soma_flow.models.vocoder import vocode
    os.makedirs(os.path.join(BANK, "laugh"), exist_ok=True)
    bs = torch.load(BASE, map_location=dev)
    M = Speaker2().to(dev).eval(); M.load_state_dict(bs["M"])
    mnorm = tuple(t.to(dev) for t in bs["mnorm"]); bnorm = tuple(t.to(dev) for t in bs["bnorm"])
    P = FlowPair().to(dev).eval(); from soma_flow.synthesis.checkpoints import p as _p
    P.load_state_dict(torch.load(_p("flow2_latest.pt"), map_location=dev)["P"])
    body = {k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(ROOT, "body_vectors.json"))).items()}
    soma = soma_body_raw(dev)
    from soma_flow.text.korean import to_ids
    rows = []
    for l in open(os.path.join(ROOT, "manifest.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["spk"].startswith("133") and r["emo"] == 1 and r["style"] in (1, 2) and LAUGH_RE.match(r["text"]) and r["nf"] < 700:
            r["ids"], r["pos"] = to_ids(r["text"]); rows.append(r)
    random.Random(2).shuffle(rows)
    seen, meta = set(), []
    for r in rows:
        if len(meta) >= n:
            break
        key = (r["spk"], r["text"])
        if key in seen:
            continue
        seen.add(key)
        m, a, z, hm = _laugh_to_soma(M, P, r, body, bnorm, mnorm, soma, dev)
        c0, c1 = max(0, a - 4), min(len(m), z + 4)
        ctx = m[c0:c1]
        w = _fade(vocode(torch.from_numpy(ctx.T), dev)[(a - c0) * 512:(z - c0) * 512])
        word = LAUGH_RE.match(r["text"]).group(1)
        np_ = _pulses(w)
        if np_ < 2 or len(w) < SR * .25:
            continue
        lv = _level_db(m)
        name = f"{len(meta):03d}_{word}"
        # B: 사람 웃음을 소마 몸 크기로 변형(음높이·공명 함께). k = 소마 음높이 / 그 사람 음높이
        k = float(np.exp(soma[-2] - body[r["spk"]][-2]))
        k = float(np.clip(k, 1.0, 1.45))
        hb = warp_mel(hm[c0:c1], k)
        vb = _level_db(hb) > np.percentile(_level_db(hb), 70)
        dist = float(np.abs(hb[vb].mean(0) - soma[:128]).mean()) if vb.any() else 9.
        np.savez(os.path.join(BANK, "laugh", name + ".npz"), mel=ctx.astype(np.float32), mel_b=hb.astype(np.float32), a=a - c0, z=z - c0)
        wb = _fade(vocode(torch.from_numpy(hb.T), dev)[(a - c0) * 512:(z - c0) * 512])
        sf.write(os.path.join(BANK, "laugh", name + "_B.wav"), wb / (np.abs(wb).max() + 1e-9) * .9, SR)
        sf.write(os.path.join(BANK, "laugh", name + ".wav"), w / (np.abs(w).max() + 1e-9) * .9, SR)      # 미리 듣기용
        meta.append(dict(file=name, word=word, kind=KIND.get(word[0], "ha"), dur=round(len(w) / SR, 2), pulses=np_,
                         rel_db=round(float(lv[a:z].max() - np.percentile(lv, 99)), 1), src=r["id"],
                         warp=round(k, 3), dist_b=round(dist, 3)))
        print(f"웃음 {len(meta)}/{n}: {word} {meta[-1]['dur']}초 끊어짐 {np_}", flush=True)
    json.dump(meta, open(os.path.join(BANK, "laugh.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def build_breaths(dev="cpu", n=60):
    from soma_flow.models.vocoder import vocode
    os.makedirs(os.path.join(BANK, "breath"), exist_ok=True)
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "manifest.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if r["spk"].startswith("133")]
    random.Random(4).shuffle(rows)
    meta, spk_count = [], {}
    for r in rows:
        if len(meta) >= n:
            break
        if spk_count.get(r["spk"], 0) >= 2:                     # 한 사람 숨이 몰리지 않게
            continue
        d = np.load(r["path"]); m = d["mel"].astype(np.float32); f0 = d["f0"].astype(np.float32)[:len(m)]
        lv = _level_db(m); top = np.percentile(lv, 95)
        unv = f0 < 1
        cand = (lv > top - 45) & (lv < top - 25) & unv
        speech = np.where(lv > top - 20)[0]
        if len(speech) < 2:
            continue
        i = speech[0]
        while i < speech[-1]:
            if cand[i]:
                j = i
                while j < speech[-1] and (cand[j] or lv[j] < top - 25):
                    j += 1
                if 15 <= j - i <= 45:
                    seg = m[i:j]
                    hi = np.exp(2 * seg[:, 80:]).sum() / (np.exp(2 * seg).sum() + 1e-12)   # 고역 비중 → 숨다움
                    if hi > .02:
                        c0, c1 = max(0, i - 4), min(len(m), j + 4)
                        name = f"{len(meta):03d}"
                        np.savez(os.path.join(BANK, "breath", name + ".npz"), mel=m[c0:c1], a=i - c0, z=j - c0)
                        meta.append(dict(file=name, dur=round((j - i) * 512 / SR, 2),
                                         rel_db=round(float(lv[i:j].mean() - np.percentile(lv, 99)), 1), src=r["id"]))
                        spk_count[r["spk"]] = spk_count.get(r["spk"], 0) + 1
                        print(f"숨 {len(meta)}/{n}: {meta[-1]['dur']}초 {meta[-1]['rel_db']}dB", flush=True)
                        break
                i = j
            i += 1
    json.dump(meta, open(os.path.join(BANK, "breath.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# ── 말하기 ────────────────────────────────────────────────────
SPLIT = re.compile(r"(ㅋ{2,}|ㅎ{2,}|(?<![가-힣])(?:아하하+|으흐흐+|하하+|호호+|흐흐+|헤헤+|히히+)(?![가-힣]))")


def _kind_of(tok):
    if tok[0] == "ㅋ":
        return ["ha", "ho"]
    if tok[0] == "ㅎ":
        return ["heu", "he"]
    return [KIND.get(tok[0], "ha")]


class Talker:
    """소마 목소리 + 웃음·숨소리"""

    def __init__(self, voice=None, dev=None, laugh_mode="soma"):
        self.laugh_mode = laugh_mode             # "soma" = 소마 몸으로 다시 그린 웃음 · "warp" = 사람 웃음을 소마 몸 크기로 변형
        from soma_flow.synthesis.infer import Voice
        self.v = voice or Voice(dev)
        self.laughs = json.load(open(os.path.join(BANK, "laugh.json"), encoding="utf-8")) if os.path.exists(os.path.join(BANK, "laugh.json")) else []
        self.breaths = json.load(open(os.path.join(BANK, "breath.json"), encoding="utf-8")) if os.path.exists(os.path.join(BANK, "breath.json")) else []
        self._cache = {}

    def _clip(self, kind, meta):
        """모음집 멜 → 지금 쓰는 보코더로 소리(앞뒤 문맥 프레임은 잘라 냄)"""
        p = os.path.join(BANK, kind, meta["file"] + ".npz")
        p_key = p + self.laugh_mode
        if p_key not in self._cache:
            from soma_flow.models.vocoder import vocode
            d = np.load(p)
            key = "mel_b" if kind == "laugh" and self.laugh_mode == "warp" and "mel_b" in d else "mel"
            w = vocode(torch.from_numpy(d[key].astype(np.float32).T), self.v.dev)
            w = w[int(d["a"]) * 512:int(d["z"]) * 512]
            if kind == "laugh":
                w = _trim_islands(w)
            w = _fade(w, 20 if kind == "breath" else 12)
            self._cache[p_key] = w / (_frame_rms(w).max() + 1e-9)           # 10ms 크기 최대 = 1
        return self._cache[p_key]

    def _laugh(self, tok, ref):
        if not self.laughs:
            return None
        want = _kind_of(tok)
        pool = [m for m in self.laughs if m["kind"] in want] or self.laughs
        n = len(tok)
        if self.laugh_mode == "warp":            # 변형 뒤 소마 음색과 가까운 웃음 위주로
            pool = sorted(pool, key=lambda m: m.get("dist_b", 9))[:max(4, len(pool) // 3)]
        pool.sort(key=lambda m: abs(m["pulses"] - min(4, max(2, n))) + random.random() * 1.5)
        m = pool[0]
        return self._clip("laugh", m) * ref * 10 ** (min(0, m["rel_db"]) / 20)

    def _breath(self, ref, max_len):
        if not self.breaths:
            return None
        pool = [m for m in self.breaths if m["dur"] <= max_len] or self.breaths
        m = random.choice(pool)
        w = self._clip("breath", m)[:int(max_len * SR)]
        return _fade(w * ref * 10 ** (m["rel_db"] / 20) * BREATH_GAIN, 20)

    def say(self, text, emotion="neutral", intensity=1, best_of=4, breath=True, room_db=ROOM_DB, budget=None, **kw):
        """budget(초): 여러 번 말해 보기에 쓸 시간 상한(Voice.synth_best). 웃음으로 나뉜 조각들이 나눠 쓴다."""
        if getattr(self.v, "laugh_token", False) and SPLIT.search(text):
            return self._say_inline(text, emotion, intensity, best_of, breath, room_db, budget=budget, **kw)
        parts = [p for p in SPLIT.split(text) if p and p.strip(" ,.")]
        if not parts:
            return np.zeros(1, np.float32)
        n_speech = max(1, sum(1 for p in parts if not SPLIT.fullmatch(p.strip())))
        part_budget = budget / n_speech if budget else None
        audio, laugh_marks = [], []
        emo_l = "happy" if emotion in ("neutral", "none") else emotion
        for p in parts:
            if SPLIT.fullmatch(p.strip()):
                laugh_marks.append(len(audio))
                audio.append(("laugh", p.strip()))
            else:
                t = p.strip(" ,")
                w = self.v.synth_best(t, n=best_of, emotion=emotion if not laugh_marks else emo_l, intensity=intensity,
                                      budget=part_budget, **kw) \
                    if best_of > 1 else self.v.synth(t, emotion=emotion, intensity=intensity, **kw)
                audio.append(("speech", w))
        sp = [w for k, w in audio if k == "speech"]
        ref = max(float(_frame_rms(w).max()) for w in sp) if sp else .1
        out = []
        gap = lambda s: np.zeros(int(SR * s), np.float32)
        if breath and random.random() < .6:                          # 말 시작 전 들숨
            b = self._breath(ref, .35)
            if b is not None:
                out += [b, gap(.05)]
        for i, (k, w) in enumerate(audio):
            if k == "laugh":
                lw = self._laugh(w, ref)
                if lw is not None:
                    out += [gap(.04), lw, gap(.08)]
            else:
                if breath:
                    w = self._fill_pauses(w, ref)
                out.append(w)
        y = np.concatenate(out).astype(np.float32)
        if room_db is not None:                   # 룸톤: 사람 녹음처럼 말하는 동안 아주 작은 공간 잡음이 깔린다(디지털 무음 방지)
            y = y + _room_tone(len(y)) * ref * 10 ** (room_db / 20)
        return y / max(1e-4, float(np.abs(y).max())) * .9

    def _say_inline(self, text, emotion, intensity, best_of, breath, room_db, budget=None, **kw):
        """웃음을 배운 세대: 'ㅋㅋ'·'하하' 를 <laugh> 기호로 바꿔 문장 전체를 한 번에 말한다.
           웃음 앞뒤 말소리가 이어져서(웃다가 말하기·말하다 웃기) 잘라 붙인 티가 나지 않는다."""
        if getattr(self.v, "nv_tokens", False):           # 비언어 기호를 배운 세대: 킥킥·한숨·음 도 기호로
            from soma_flow.text.korean import nv_auto
            t = nv_auto(text)
        else:
            t = re.sub(r"\s+", " ", SPLIT.sub(" [웃음] ", text)).strip()
        emo = "happy" if emotion in ("neutral", "none") else emotion
        w = self.v.synth_best(t, n=best_of, emotion=emo, intensity=intensity, budget=budget, **kw) if best_of > 1 \
            else self.v.synth(t, emotion=emo, intensity=intensity, **kw)
        ref = float(_frame_rms(w).max())
        out = []
        if breath and random.random() < .6:
            b = self._breath(ref, .35)
            if b is not None:
                out += [b, np.zeros(int(SR * .05), np.float32)]
        out.append(self._fill_pauses(w, ref) if breath else w)
        y = np.concatenate(out).astype(np.float32)
        if room_db is not None:
            y = y + _room_tone(len(y)) * ref * 10 ** (room_db / 20)
        return y / max(1e-4, float(np.abs(y).max())) * .9

    def _fill_pauses(self, w, ref):
        """말 안의 쉼(180ms 이상, 거의 무음)에 숨을 넣는다. 사람 녹음처럼 쉼표·마침표 뒤에서만 쉬므로 쉼 = 숨 자리."""
        n = int(SR * .01); k = len(w) // n
        if k < 30:
            return w
        e = 20 * np.log10(np.sqrt((w[:k * n].reshape(k, n) ** 2).mean(1)) + 1e-9)
        sil = e < e.max() - 45
        act = np.where(~sil)[0]
        w = w.copy()
        i = act[0] if len(act) else k
        while i < (act[-1] if len(act) else 0):
            if sil[i]:
                j = i
                while j < act[-1] and sil[j]:
                    j += 1
                if j - i >= 18 and random.random() < .8:
                    L = (j - i) * n
                    b = self._breath(ref, (L - int(SR * .06)) / SR)
                    if b is not None:
                        s = i * n + max(0, (L - len(b)) // 2)
                        w[s:s + len(b)] += b[:len(w) - s]
                i = j
            i += 1
        return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "say"])
    ap.add_argument("text", nargs="?", default="ㅋㅋ 아니 근데 이건 좀 아니지 않아? 진짜 웃기다, 다시 해 볼까?")
    ap.add_argument("--dev", default="cpu")
    a = ap.parse_args()
    if a.cmd == "build":
        os.environ["LUNA_VOCODER_FT"] = "0"          # 모음집 품질 확인은 원래 보코더로(학습 중인 보코더 영향 없게)
        build_breaths(a.dev)
        build_laughs(a.dev)
    else:
        t = Talker(dev=a.dev)
        sf.write(os.path.join(HERE, "say.wav"), t.say(a.text), SR)
        print("저장:", os.path.join(HERE, "say.wav"), getattr(t.v, "last_pick", None))


if __name__ == "__main__":
    main()
