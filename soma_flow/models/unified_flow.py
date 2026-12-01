"""말하기 + 노래 커버 통합 모델: 멜 flow 하나가 두 입구(텍스트 → 말하는 법 모델 / 원곡 보컬 → 노래 입구)를 받는다.

SingVC 본체(inp · f0p · temb · gemb · blocks · norm · out)는 말하기 MelFlow(CondFlow) 와 모양이 같다(148개 중 136개).
→ SingVC 를 만들되 그 층들을 '말하기 멜 flow 의 층 그 자체'로 바꿔 끼운다(가중치 복사가 아니라 같은 Parameter 공유).
  노래 전용으로 남는 것은 노래 입구 4개뿐: cproj(발음 내용 → 흐린 멜) · cmix · loud · body(몸 → g).
  말하기 전용: hid · kind · inpos (텍스트 쪽 조건). 음높이 곡선 flow(P.pitch)는 말하기 전용.
→ 학습하면 말하기 배치와 노래 배치가 같은 본체를 함께 바꾼다. 저장 파일도 flow2_latest 하나(노래 입구 포함).
  sing_test·sing.pairs 같은 기존 도구용으로 singvc_<세대>_latest.pt 를 '내보내기'(같은 가중치의 보기)로 쓴다.

계보(저자 지정): v6c 노래(v6a 말하기 flow 에서 시작) → v6b = v6c 본체 + v6a 말하기 전용 층 + 방송 데이터로 함께 학습
                  → v7 = v6b 통합 flow 를 512차원 말하는 법 모델에 맞춰 이어받음."""
import json
import os
from soma_flow.paths import SING_CKPT_DIR, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import os
import random

import numpy as np
import torch
import os

SING_DIR = os.environ.get("LUNA_SING_DIR", os.path.join(SOMA_DATA_ROOT, r"sing_v5"))
SING_CK = SING_CKPT_DIR
SHARED = ("inp", "f0p", "temb", "gemb", "blocks", "norm", "out")
SING_ONLY = ("cproj", "cmix", "loud", "body", "bmod", "null", "grl", "art")
SING_ARTIC_P_NONE = 0.15                          # 노래 배치에서 기관 입력을 끄는 비율(말하기 p_none 과 같게)
CFG_DROP = float(os.environ.get("LUNA_SING_CFG_DROP", "0.15"))   # V8: 0 — 빈 몸 학습이 "몸 없으면 원곡 음색을 발음 특징에서 베껴라"를 가르쳐 새어 듦을 키웠음(11/27 A/B)
GRL_W = float(os.environ.get("LUNA_SING_GRL_W", "0.02"))


def _sing():
    import sys
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if root not in sys.path:
        sys.path.insert(0, root)
    from soma_flow.models import singing as SM
    from soma_flow.training import singing_data as ST
    return SM, ST


def tie(mel_flow, s_sd=None):
    """멜 flow 의 본체를 공유하는 SingVC 를 만든다. 돌려준 S 의 노래 전용 층만 새 Parameter.
    LUNA_SING_SEP_GEMB=1 (또는 체크포인트 S 에 gemb 가 있음): 노래 전용 gemb(256→512)와 body(258→256→256)를 분리하고
    bmod·null·grl 을 끈다 → 말하기 gemb(512→512)와 스케일 충돌 없이 v6b 원본 노름(41.1)을 그대로 유지."""
    SM, _ = _sing()
    sep = (os.environ.get("LUNA_SING_SEP_GEMB") == "1") or (isinstance(s_sd, dict) and "gemb.weight" in s_sd)
    if sep:
        gdim = int(s_sd["gemb.weight"].shape[1]) if (isinstance(s_sd, dict) and "gemb.weight" in s_sd) else 256
        bm = os.environ.get("LUNA_SING_BODYMOD") == "1"
        bc = False
    else:
        gdim = mel_flow.gemb.in_features                  # v6 = 256, v7 = 512 (예전엔 256 고정 → v7 에서 모양 오류)
        bm_env = os.environ.get("LUNA_SING_BODYMOD")
        bm = (bm_env == "1") if bm_env is not None else (gdim != 256)
        bc = gdim != 256 and bm_env != "0"
    art = (os.environ.get("LUNA_SING_ARTIC") == "1") or (isinstance(s_sd, dict) and any(k.startswith("art.") for k in s_sd))
    S = SM.SingVC(d=mel_flow.d, gdim=gdim, body_mod=bm, body_cfg=bc, artic=art).to(next(mel_flow.parameters()).device)
    assert S.inp.weight.shape == mel_flow.inp.weight.shape, "멜 flow 입력 모양이 SingVC 와 다릅니다"
    for n in SHARED:
        if sep and n == "gemb":
            continue
        setattr(S, n, getattr(mel_flow, n))
    S._sep_gemb = sep
    S.cfg_drop = CFG_DROP if S.null is not None else 0.0
    return S


def load_sing_matching(S, sd, speaker=None):
    """노래 입구 가중치를 모양이 맞는 것만 넣는다(v6b 의 256차원 body → v7 512차원은 건너뜀).
    body 가 안 맞으면 말하는 법 모델(Speaker7)의 body 로 시작 → 말하는 소마와 노래하는 소마가 같은 몸 표현에서 출발."""
    cur = S.state_dict()
    ok = {k: v for k, v in (sd or {}).items() if k in cur and cur[k].shape == v.shape}
    S.load_state_dict(ok, strict=False)
    body_ok = all(k in ok for k in cur if k.startswith("body."))
    if not body_ok and speaker is not None and hasattr(speaker, "body"):
        sb = {k: v for k, v in speaker.body.state_dict().items()}
        if all(sb[k].shape == S.body.state_dict()[k].shape for k in sb):
            S.body.load_state_dict(sb); body_ok = "speaker"
    names = SING_ONLY + (("gemb",) if getattr(S, "_sep_gemb", False) else ())
    return sorted({k.split(".")[0] for k in cur if k.split(".")[0] in names and k not in ok}), body_ok


def sing_only_params(S):
    names = SING_ONLY + (("gemb",) if getattr(S, "_sep_gemb", False) else ())
    out = []
    for n in names:
        m = getattr(S, n, None)
        if isinstance(m, torch.nn.Parameter):
            out.append(m)
        elif m is not None:
            out += list(m.parameters())
    return out


def sing_only_state(S):
    names = SING_ONLY + (("gemb",) if getattr(S, "_sep_gemb", False) else ())
    return {k: v for k, v in S.state_dict().items() if k.split(".")[0] in names}


def load_singvc(S, path, dev):
    """SingVC 체크포인트(예: v6c)를 통째로 넣는다 → 공유 본체(=말하기 멜 flow)와 노래 입구가 모두 그 값이 된다."""
    st = torch.load(path, map_location=dev, weights_only=False)
    S.load_state_dict(st["model"])
    return st


def export(S, path, base, flow, step):
    """기존 도구(sing_test · sing.pairs)가 읽는 SingVC 형식으로 내보낸다(같은 가중치)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(model=S.state_dict(), cfg=getattr(S, "cfg", None), step=step, base=base, flow=flow, unified=True), path + ".tmp")
    os.replace(path + ".tmp", path)


class SingData:
    """노래 학습 데이터(soma_flow.training.singing_data 과 같은 원천·가중치·제외 규칙). batch() → soma_flow.training.singing_data.collate 결과."""

    def __init__(self, bnorm, batch=8, crop=None, seed=0, need_wav=False):
        _, ST = _sing()
        self.ST = ST
        rows = ST.clean_rows([json.loads(l) for l in open(os.path.join(SING_DIR, "manifest.jsonl"), encoding="utf-8")])
        self.body = json.load(open(os.path.join(SING_DIR, "body_vectors.json")))
        rows = [r for r in rows if r["spk"] in self.body and r["nf"] >= 80 and r["src"] not in ST.DROP_SRC
                and not any(x in r["id"] for x in ST.DROP_ID) and (r.get("has_wav") or not need_wav)]
        lt = os.path.join(SING_DIR, "lyric_test.json")
        if os.path.exists(lt):
            held = {x["id"] for x in json.load(open(lt, encoding="utf-8"))}
            rows = [r for r in rows if r["id"] not in held]
        spk = sorted({r["spk"] for r in rows})
        val_spk = set(spk[1::23])                                  # soma_flow.training.singing_data 과 같은 검증 가수 제외
        self.val = [r for r in rows if r["spk"] in val_spk and 300 < r["nf"] < 900][:6]
        rows = [r for r in rows if r["spk"] not in val_spk]
        by = {}
        for r in rows:
            by.setdefault(r["src"], []).append(r)
        self.by, self.names = by, list(by)
        w = np.array([ST.WEIGHTS.get(k, 1.) for k in self.names]); self.cw = np.cumsum(w / w.sum())
        self.rw = {k: np.cumsum(np.array([float(np.clip((np.exp(self.body[r["spk"]][-2]) - 140) / 100 * 1.25 + .25, .25, 1.5)) for r in v])
                                * np.array(ST.hi_weights(v))) for k, v in by.items()}     # 여성 가수 우선 × 고음 구절 우선
        self.bnorm, self.bs, self.crop = bnorm, batch, crop or ST.CROP
        self.rnd = random.Random(seed)
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(4)
        self.nxt = None
        self.n = len(rows)

    def _draw(self):
        b = []
        for _ in range(self.bs):
            src = self.names[int(np.searchsorted(self.cw, self.rnd.random()))]
            cw = self.rw[src]
            b.append(self.by[src][int(np.searchsorted(cw, self.rnd.random() * cw[-1]))])
        return b

    def _load(self):
        out = []
        for r in self._draw():
            it = self.ST.item(r, self.body, self.bnorm, crop=self.crop, rnd=self.rnd)
            it["row"] = r
            out.append(it)
        return out

    def items(self):
        if self.nxt is None:
            self.nxt = self.pool.submit(self._load)
        it = self.nxt.result()
        self.nxt = self.pool.submit(self._load)
        return it


def sing_step(S, head, items, mnorm, bnorm, dev, lam=0.5):
    """soma_flow.training.singing_data 의 한 단계와 같은 손실(flow matching + 그린 멜의 가사·음정 보존). (손실, 기록)"""
    _, ST = _sing()
    x, c, f, l, bv, pad, band = ST.collate(items, mnorm, bnorm, dev)
    if getattr(S, "art", None) is not None:          # 기관 상수: 학습 때만 15% 끔 → 커버에서 안 줘도 원래대로 동작
        a = ST.art_batch(items, dev)
        if S.training:
            a = a * (torch.rand(a.shape[0], 1, device=dev) >= SING_ARTIC_P_NONE).float()
        S._art = a
    try:
        fm, x1h, tt = ST.flow_loss_xhat(S, x, c, f, l, bv, pad, band)
    finally:
        S._art = None
    rc, rp, rv = ST.aux_loss(head, x, c, f, pad)
    for p_ in head.parameters():
        p_.requires_grad_(False)
    gc_, gp, gv = ST.aux_loss(head, x1h, c, f, pad)
    for p_ in head.parameters():
        p_.requires_grad_(True)
    wt = float((tt ** 2).mean())
    loss = fm + rc + rp + rv + lam * wt * (gc_ + 2 * gp + gv)
    rec = dict(s_fm=fm.item(), s_cont=gc_.item(), s_pitch=gp.item())
    if getattr(S, "grl", None) is not None and S._mu is not None:
        mu, pd = S._mu; S._mu = None
        m = (~pd)[..., None].float()
        mm = (mu.float() * m).sum(1) / m.sum(1).clamp(min=1)
        pred = S.grl(_GradRev.apply(mm, 1.0))
        lg = torch.nn.functional.mse_loss(pred, bv.float())
        loss = loss + GRL_W * lg
        rec["s_grl"] = lg.item()
    return loss, rec


class _GradRev(torch.autograd.Function):
    """앞으로는 그대로, 뒤로는 기울기 부호를 뒤집는다 → cproj 가 몸(가수) 정보를 덜 담게"""
    @staticmethod
    def forward(ctx, x, s):
        ctx.s = s
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.s * g, None


@torch.no_grad()
def body_sens(S, items, mnorm, bnorm, dev, cfg=1.0, steps=8):
    """몸 민감도 = (다른 가수 몸으로 바꿨을 때 멜 차이) ÷ (같은 몸·다른 시드 차이). 클수록 음색 설정이 잘 듣는다. 목표 3 이상."""
    _, ST = _sing()
    was = S.training; S.eval()
    x, c, f, l, bv, pad, band = ST.collate(items, mnorm, bnorm, dev)
    m = (~pad)[..., None].float()
    def gen(b, seed):
        torch.manual_seed(seed); return S.sample(c, f, l, b, pad, steps=steps, temp=0.3, cfg=cfg).float()
    a1, a2 = gen(bv, 0), gen(bv, 1)
    b1 = gen(bv.roll(1, 0), 0)
    d = lambda u, v: float(((u - v).abs() * m).sum() / (m.sum() * u.shape[-1]))
    seed_d, body_d = d(a1, a2), d(a1, b1)
    S.train(was)
    return dict(sens=round(body_d / max(seed_d, 1e-6), 3), body_d=round(body_d, 4), seed_d=round(seed_d, 4))


def new_head(dev, path=None):
    _, ST = _sing()
    h = ST.AuxHead().to(dev)
    if path and os.path.exists(path):
        h.load_state_dict(torch.load(path, map_location=dev)["head"])
    return h


def singvc_path(tag):
    return os.path.join(SING_CK, f"singvc{tag}_latest.pt")


def singaux_path(tag):
    return os.path.join(SING_CK, f"singaux{tag}_latest.pt")

