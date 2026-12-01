"""말하는 법 모델 v6: base_v5 → base_v6. 다국어(소리 특징 입력) + 사람다움 중심 대규모 학습. 꺼져도 다시 실행하면 이어서.
사용: python -m soma_flow.training.legacy_train_v6 [--dev cuda:0] [--steps 150000]

원천(가중치 = WEIGHTS)
  studio   014·133 스튜디오(전 대역)    — 소마 음색·한국어 기본기. 사람다움의 기준
  emotion  감정 자유대화 7감정          — 사람다움(억양 폭, 감정)
  kspon    KsponSpeech 구어            — 구어 리듬·머뭇거림
  en / ja  Hi-Fi TTS · JSUT·JVS
  cmn      AISHELL-3(전 대역) + FLEURS 중국어(7.6kHz 아래)
  vi / th  FLEURS(7.6kHz 아래)
한·일·영은 기존 기호 + 특징(기호에서 자동), 성조 언어는 soma_flow.text.ipa 특징만(known=0).
증류(합성) 데이터는 쓰지 않는다 — 전부 사람 녹음.
"""
import argparse
import os
from soma_flow.paths import workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import random
import re
import time

import numpy as np
import torch

from soma_flow.text.ipa import BOUND as IB, KIND_BOUND, tokens
from soma_flow.text.korean import ID, KIND, to_ids
from soma_flow.data.audio_spec import COLLOQ_DIR as KS, HI_BIN, MULTI_DIR as V5
from soma_flow.models.acoustic import NMEL, Speaker2, feat_table
from soma_flow.training.legacy_train_v2 import CK, ROOT, batches, collate, load_rows, prefetch
from soma_flow.training.legacy_train_kspon import kspon_rows, step_loss
from soma_flow.training.legacy_train_v5 import v5_rows
import os

HERE = workdir("speech_v6")
V6 = os.path.join(SOMA_DATA_ROOT, r"v6_mel")
LOG = os.path.join(HERE, "v6_log.jsonl")
SRC_BASE, OUT_BASE, LP = os.path.join(CK, "base_v5.pt"), os.path.join(CK, "base_v6.pt"), os.path.join(CK, "v6_latest.pt")
WEIGHTS = dict(soma_self=2.0, nv=1.0, stream=2.5, auglo=1.5, aug=3.0, studio=3.0, emotion=0.8, kspon=1.5, en=1.2, ja=1.2, cmn=1.5, vi=1.0, th=1.0)
ROWS_CACHE = os.path.join(V6, "rows_v6.json")


def v6_rows():
    """성조 언어 문장 → 기호 번호(경계만 실제 번호, 소리는 '_' 자리) + 특징 + 종류 + known."""
    if os.path.exists(ROWS_CACHE) and os.path.getmtime(ROWS_CACHE) > os.path.getmtime(os.path.join(V6, "manifest.jsonl")):
        rows = json.load(open(ROWS_CACHE, encoding="utf-8"))
    else:
        rows = []
        for l in open(os.path.join(V6, "manifest.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            if r.get("src") == "distill":
                continue
            try:
                tk = tokens(r["text"], r["lang"])
            except Exception:
                continue
            ids, kind, known, feat = [], [], [], []
            for t in tk:
                if t["kind"] == KIND_BOUND and t["ipa"] in ID:
                    ids.append(ID[t["ipa"]]); known.append(1)
                else:
                    ids.append(ID["_"]); known.append(0)
                kind.append(int(t["kind"])); feat.append(np.round(t["feat"], 3).tolist())
            r.update(ids=ids, pos=[list(t["pos"]) for t in tk], kind=kind, known=known, feat=feat)
            r["band"] = int(r["band"]) if r.get("band") else NMEL
            r.setdefault("emo", 0); r.setdefault("inten", 1); r.setdefault("style", 0)   # 낭독체, 감정 없음 (en/ja 와 같음)
            rows.append(r)
        json.dump(rows, open(ROWS_CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    out = {}
    for r in rows:
        r.setdefault("emo", 0); r.setdefault("inten", 1); r.setdefault("style", 0)    # 예전 캐시에도 적용
        if len(r["ids"]) + 2 < r["nf"] < 1100 and r["nf"] / len(r["ids"]) < 25:
            out.setdefault(r["lang"], []).append(r)
    return out


FT = None
AUG = os.path.join(V6, "aug")


AUGLO = os.path.join(V6, "aug_low")
STREAM = os.path.join(V6, "stream")   # 방송 정제(prep_stream --merge 결과). 화자 구분 없음: spk = 조각


def aug_rows(body, d=None):
    rows = []
    for l in open(os.path.join(d or AUG, "manifest.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["spk"] not in body:
            continue
        try:
            r["ids"], r["pos"] = to_ids(r["text"])
        except Exception:
            continue
        if len(r["ids"]) + 2 < r["nf"] < 1400 and r["nf"] / len(r["ids"]) < 25:
            rows.append(r)
    return rows


def extras(b, dev):
    N = max(len(r["ids"]) for r in b)
    B = len(b)
    feat = np.zeros((B, N, FT.shape[1]), np.float32); kind = np.zeros((B, N), np.int64); known = np.ones((B, N), np.float32)
    for i, r in enumerate(b):
        n = len(r["ids"])
        if "feat" in r:
            feat[i, :n] = np.asarray(r["feat"], np.float32); kind[i, :n] = r["kind"]; known[i, :n] = r["known"]
        else:
            ids = np.asarray(r["ids"]); feat[i, :n] = FT[ids]; kind[i, :n] = np.asarray(KIND)[ids]
    return torch.from_numpy(feat).to(dev), torch.from_numpy(kind).to(dev), torch.from_numpy(known).to(dev)


def main():
    global FT
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--frames", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--src", default=None, help="출발 모델(기본 base_v5)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--latest", default=None)
    ap.add_argument("--aug", action="store_true", help="v6a: 소마 몸 근처 증강 데이터($SOMA_DATA_ROOT/v6_mel\aug) 섞기")
    ap.add_argument("--soma_self", action="store_true", help="소마 자기학습(v6a 합성) 섞기 — 11/24 부터 기본 끔(증강과 같은 품질 문제)")
    ap.add_argument("--stream", action="store_true", help="v6b: 방송 정제 데이터(대화체·리액션) 섞기")
    ap.add_argument("--ctl", action="store_true", help="목소리 조절값(soma_flow.models.controls) 을 모델 입력으로 함께 학습")
    ap.add_argument("--ctl-drop", type=float, default=0.25, help="조절값 전체를 빼는 비율(조절값 없이도 말하게)")
    ap.add_argument("--ctx", action="store_true", help="문장 의미·앞 문장 문맥(soma_flow.models.context_embed) 을 입력으로 함께 학습")
    a = ap.parse_args()
    global SRC_BASE, OUT_BASE, LP, LOG
    if a.src: SRC_BASE = os.path.join(CK, a.src)
    if a.out: OUT_BASE = os.path.join(CK, a.out)
    if a.latest: LP = os.path.join(CK, a.latest); LOG = os.path.join(HERE, a.latest.replace(".pt", "_log.jsonl"))
    dev = torch.device(a.dev)
    FT = feat_table()
    src = torch.load(SRC_BASE, map_location=dev, weights_only=False)
    mnorm = tuple(t.to(dev) for t in src["mnorm"]); bnorm = tuple(t.to(dev) for t in src["bnorm"])
    M = Speaker2().to(dev); M.load_state_dict(src["M"])
    # v6b 비언어 기호: 출발 모델에 없던 줄은 <laugh>(이미 배운 웃음) 값에서 시작 → 처음부터 '사람 소리 아닌 것' 쪽에 놓인다
    from soma_flow.text.korean import ID as _ID, NV_SYMS
    n_old = src["M"]["emb.weight"].shape[0]
    with torch.no_grad():
        for _s in NV_SYMS:
            if _ID[_s] >= n_old:
                M.emb.weight[_ID[_s]] = M.emb.weight[_ID["<laugh>"]] + 0.02 * torch.randn_like(M.emb.weight[_ID["<laugh>"]])
    # 새로 붙인 특징층·unk 는 조금 높은 학습률
    new = [M.feat.weight, M.feat.bias, M.unk]
    CT, CST = {}, None
    if a.ctl:
        from soma_flow.models import controls as CTLM
        import torch.nn as nn
        from soma_flow.models.acoustic import D as DM
        CT, CST = CTLM.load()
        CST = tuple(torch.tensor(x, device=dev) for x in CST)
        # 조절값 → 조건 벡터 g 에 더함(0 시작 → 처음엔 v6 와 똑같은 출력). 값 + '이 값을 지정했는가' 표시
        M.ctl = nn.Sequential(nn.Linear(2 * CTLM.NC, DM), nn.SiLU(), nn.Linear(DM, DM)).to(dev)
        nn.init.zeros_(M.ctl[2].weight); nn.init.zeros_(M.ctl[2].bias)
        M._ctl = None
        _cond = M.cond

        def cond(body, emo, inten, style):
            g = _cond(body, emo, inten, style)
            return g if M._ctl is None else g + M.ctl(M._ctl.to(g.dtype))

        M.cond = cond
        new += list(M.ctl.parameters())
        print(f"조절값 {CTLM.NC}개를 입력으로 학습 (측정된 클립 {len(CT)}개)", flush=True)
    CX, PREV = {}, {}
    if a.ctx:
        from soma_flow.models import context_embed as CXM
        import torch.nn as nn
        from soma_flow.models.acoustic import D as DM
        CX = CXM.load()
        pp = CXM.OUT.replace(".npz", "_prev.json")
        PREV = json.load(open(pp, encoding="utf-8")) if os.path.exists(pp) else {}
        # 문장 뜻(384) + 앞 문장 뜻(384) + 앞 문장 있음(1) → 조건 벡터 g 에 더함(0 시작 → 처음엔 출력 그대로)
        M.ctxp = nn.Sequential(nn.Linear(2 * CXM.DIM + 1, DM), nn.SiLU(), nn.Linear(DM, DM)).to(dev)
        nn.init.zeros_(M.ctxp[2].weight); nn.init.zeros_(M.ctxp[2].bias)
        M._ctx = None
        _cond2 = M.cond

        def cond2(body, emo, inten, style):
            g = _cond2(body, emo, inten, style)
            return g if M._ctx is None else g + M.ctxp(M._ctx.to(g.dtype))

        M.cond = cond2
        new += list(M.ctxp.parameters())
        print(f"문맥 입력 켬: 문장 뜻 {len(CX)}개 · 앞 문장 이어짐 {len(PREV)}개", flush=True)
    nid = {id(p) for p in new}
    opt = torch.optim.AdamW([dict(params=[p for p in M.parameters() if id(p) not in nid]),
                             dict(params=new, lr_mult=5.0)], a.lr, betas=(.9, .98), weight_decay=1e-2)
    step = 0
    if os.path.exists(LP):
        s = torch.load(LP, map_location=dev, weights_only=False)
        M.load_state_dict(s["M"]); opt.load_state_dict(s["opt"]); step = s["step"]
        print("이어서:", step, flush=True)
    body = {k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(ROOT, "body_vectors.json"))).items()}
    for d in (KS, V5, V6) + ((AUG, AUGLO) if a.aug else ()) + ((STREAM,) if a.stream else ()):
        bp = os.path.join(d, "body_vectors.json")
        if os.path.exists(bp):
            body.update({k: np.array(v, np.float32) for k, v in json.load(open(bp)).items()})
    spk = sorted(k for k in body if k.startswith("014/") or k.startswith("133/"))
    val = set(spk[3::45])
    groups = dict(studio=[r for r in load_rows() if r["spk"] in body and r["spk"] not in val],
                  kspon=[r for r in kspon_rows() if r["spk"] in body] if os.path.exists(os.path.join(KS, "manifest.jsonl")) else [])
    for k, v in v5_rows().items():
        groups[k] = [r for r in v if r["spk"] in body]
    for k, v in v6_rows().items():
        groups.setdefault(k, []).extend(r for r in v if r["spk"] in body)
    if a.aug:
        groups["aug"] = aug_rows(body)
        if os.path.exists(os.path.join(AUGLO, "manifest.jsonl")):
            groups["auglo"] = aug_rows(body, AUGLO)
    if a.stream:
        groups["stream"] = aug_rows(body, STREAM)
    SOMA_SELF = os.path.join(V6, "soma_self")
    if a.soma_self and os.path.exists(os.path.join(SOMA_SELF, "manifest.jsonl")):          # 소마 자기 학습(가장 좋은 자기 소리) — 소마 몸을 학습 분포 안으로
        body.update({k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(SOMA_SELF, "body_vectors.json"))).items()})
        groups["soma_self"] = aug_rows(body, SOMA_SELF)
    # 드문 비언어 기호([숨]·[음]·[킥킥]·[한숨])가 든 문장은 따로 묶어 더 자주 뽑는다(웃음은 이미 충분)
    _nv = [r for k in ("kspon", "stream") for r in groups.get(k, []) if re.search(r"\[(숨|음|킥킥|한숨)\]", r.get("text", ""))]
    if _nv:
        groups["nv"] = _nv
    groups = {k: v for k, v in groups.items() if len(v) >= 50}
    print("원천별 문장:", {k: len(v) for k, v in groups.items()}, flush=True)
    names = list(groups); w = np.array([WEIGHTS.get(k, 1.) for k in names]); w = w / w.sum()
    lr = lambda s: a.lr * min(1.0, s / 2000) * max(.1, 1 - s / a.steps)
    rng = random.Random(step)

    def stream():
        its = {k: iter(()) for k in names}
        while True:
            k = names[int(np.searchsorted(np.cumsum(w), rng.random()))]
            b = next(its[k], None)
            if b is None:
                its[k] = iter(batches(groups[k], a.frames)); b = next(its[k])
            yield k, b

    def prep(item):
        k, b = item
        K = min(int(r.get("band") or (NMEL if k == "studio" else HI_BIN)) for r in b)
        c = None
        if a.ctl:
            B = len(b)
            v = torch.zeros(B, len(CST[0]), device=dev); m = torch.zeros_like(v)
            for i, r in enumerate(b):
                x = CT.get(r["path"])
                if x is not None:
                    v[i] = ((torch.tensor(x, device=dev) - CST[0]) / CST[1]).clamp(-4, 4); m[i] = 1
            m = m * (torch.rand(B, 1, device=dev) >= a.ctl_drop) * (torch.rand_like(m) >= 0.1)   # 전체/일부 조절값 빼기
            c = torch.cat([v * m, m], 1)
        cx = None
        if a.ctx:
            from soma_flow.models.context_embed import DIM as _CD
            B = len(b)
            cur = torch.zeros(B, _CD); prv = torch.zeros(B, _CD); hp = torch.zeros(B, 1)
            for i, r in enumerate(b):
                e = CX.get(r.get("text"))
                if e is not None and random.random() >= 0.15:          # 15% 는 뜻 없이도 말하게
                    cur[i] = torch.from_numpy(e.astype(np.float32))
                pt = PREV.get(r.get("id"))
                if pt is not None and pt in CX and random.random() >= 0.3:
                    prv[i] = torch.from_numpy(CX[pt].astype(np.float32)); hp[i] = 1
            cx = torch.cat([cur, prv, hp], 1).to(dev)
        return k, K, collate(b, mnorm, body, bnorm, dev), (extras(b, dev), (c, cx))

    logf = open(LOG, "a", encoding="utf-8"); t0 = time.time(); acc = {}; best = 9e9
    M.train()
    for k, K, batch, (ex, (cc, cxv)) in prefetch(stream(), prep, depth=4, workers=3):
        if step >= a.steps:
            break
        for gr in opt.param_groups:
            gr["lr"] = lr(step + 1) * gr.get("lr_mult", 1.0)
        M._extra = ex
        if a.ctl:
            M._ctl = cc
        if a.ctx:
            M._ctx = cxv
        with torch.autocast("cuda", torch.bfloat16, enabled=not a.fp32):
            loss, parts = step_loss(M, *batch, K=K)
        M._extra = None
        if not torch.isfinite(loss):
            continue
        opt.zero_grad(set_to_none=True); loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)):
            continue
        opt.step(); step += 1
        a_ = acc.setdefault(k, {"n": 0}); a_["n"] += 1
        for n, v in parts.items():
            a_[n] = a_.get(n, 0) + v
        if step % 200 == 0:
            rec = dict(step=step, of=a.steps, lr=round(lr(step), 7), sps=round(200 / (time.time() - t0), 2), t=time.strftime("%H:%M:%S"))
            for g_, d in acc.items():
                rec.update({f"{g_}_{n}": round(v / d["n"], 4) for n, v in d.items() if n != "n"})
            acc = {}; t0 = time.time()
            logf.write(json.dumps(rec, ensure_ascii=False) + "\n"); logf.flush(); print(rec, flush=True)
            sr = rec.get("studio_rec")
            if sr is not None:
                if step > 3000 and sr > best * 1.3 + .05 and os.path.exists(LP):
                    s = torch.load(LP, map_location=dev, weights_only=False)
                    M.load_state_dict(s["M"]); opt.load_state_dict(s["opt"]); step = s["step"]; a.lr *= .5
                    print(f"[붕괴 감지] 되돌림 → {step}단계, 학습률 {a.lr}", flush=True)
                    continue
                best = min(best, sr)
        if step % 2000 == 0:
            torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=step), LP + ".tmp"); os.replace(LP + ".tmp", LP)
    torch.save(dict(M=M.state_dict(), opt=opt.state_dict(), step=step), LP)
    sd = {k_: v_ for k_, v_ in M.state_dict().items() if not k_.startswith(("ctl.", "ctxp."))}
    extra_ctl = dict(ctl=M.ctl.state_dict(), ctl_mean=CST[0].cpu(), ctl_std=CST[1].cpu(), ctl_keys=CTLM.KEYS) if a.ctl else {}
    if a.ctx:
        extra_ctl.update(ctx=M.ctxp.state_dict(), ctx_model='intfloat/multilingual-e5-small')
    torch.save(dict(M=sd, **extra_ctl, opt=opt.state_dict(), step=src["step"] + step, mnorm=src["mnorm"], bnorm=src["bnorm"],
                    v6_steps=step, nv_tokens=True, from_base=SRC_BASE, emo7=True, ipa=True,
                    langs=["ko", "ja", "en", "cmn", "vi", "th", "+ipa"]), OUT_BASE)
    print(f"완료: {OUT_BASE}", flush=True)


if __name__ == "__main__":
    main()
