"""발음 심판: 멜(정규화) → 음소 기호열을 읽는 작은 인식기(CTC). 실제 사람 녹음으로만 학습하고 고정해서,
flow 학습 때 '그린 멜에서 그 음소가 실제로 읽히는가'를 손실로 준다((이전 버전 모듈 train_flow2), LUNA_FLOW_CTC=1).
→ 첫 시도부터 발음이 맞게 그리도록 학습 단계에서 강제한다(여러 번 뽑아 고르기 대신).

구조: Conv 4층(시간 해상도 그대로) + BiGRU 2층 + 선형(기호 수 + 빈칸). 비언어·경계 기호는 '빈칸'으로 합친다(소리 아님).
학습 데이터: 스튜디오 + 구어(kspon) + 방송 정제(있으면). 멜 대역은 녹음이 담은 아래쪽만 보게 무작위로 위쪽을 가린다.
사용: python -m soma_flow.models.phone_ctc [--dev cuda:0] [--steps 30000]   → tts2/ckpt/phone_ctc.pt (+ 검증 음소 오류율)
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from soma_flow.text.korean import SYMS, ID
from soma_flow.models.acoustic import NMEL
from soma_flow.training.legacy_train_v2 import CK, collate, load_rows

OUT = os.path.join(CK, "phone_ctc.pt")
SKIP = {s for s in SYMS if s.startswith("<") or s in ("_", ",", ".", "?", "!")}
SKIP_IDS = torch.tensor([ID[s] for s in SKIP])
NC = len(SYMS)            # 0 번(<pad>)을 CTC 빈칸으로 쓴다


class PhoneCTC(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        L, c = [], NMEL
        for d in (1, 2, 1, 2):
            L += [nn.Conv1d(c, h, 5, padding=2 * d, dilation=d), nn.GroupNorm(8, h), nn.SiLU()]
            c = h
        self.conv = nn.Sequential(*L)
        self.rnn = nn.GRU(h, h, 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * h, NC)

    def forward(self, x):                   # x (B,T,128) 정규화 멜 → (B,T,NC) log-prob
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.rnn(h)
        return self.out(h).log_softmax(-1)


def targets(ids, nx):
    """기호열에서 소리 아닌 기호를 뺀 CTC 정답"""
    skip = SKIP_IDS.to(ids.device)
    tg, ln = [], []
    for i in range(ids.shape[0]):
        s = ids[i, :nx[i]]
        s = s[~torch.isin(s, skip)]
        tg.append(s); ln.append(len(s))
    return torch.cat(tg), torch.tensor(ln, device=ids.device)


def ctc_loss(model, x, ids, nx, ny):
    # 고정한 심판(eval)을 거쳐 기울기를 그림 쪽으로 보낼 때: cuDNN GRU 는 eval 모드 역전파를 못 한다(11/23 v6b 6_flow 실패)
    # → 이 계산만 cuDNN 을 끄고 기본 GRU 로(드롭아웃은 꺼진 그대로, 결과 같음)
    # 11/29: cuDNN 을 끄면 GRU 가 프레임마다 작은 연산을 반복해 S2 시간의 63% 를 차지했다.
    #   GRU dropout 0 · GroupNorm 이라 train 모드도 계산이 같다(출력 차 7e-4, 기울기 차 0.02%) → train 모드 + cuDNN 으로 2.7배.
    #   가중치는 고정(requires_grad False)이라 심판은 배우지 않는다. LUNA_CTC_CUDNN=0 이면 예전 방식.
    if os.environ.get("LUNA_CTC_CUDNN", "1") == "1" and x.is_cuda:
        was = model.training
        model.train()
        try:
            lp = model(x.float())
        finally:
            model.train(was)
    else:
        with torch.backends.cudnn.flags(enabled=False):
            lp = model(x.float())
    tg, tl = targets(ids, nx)
    ok = tl > 0
    if not ok.any():
        return x.new_zeros(())
    l = F.ctc_loss(lp.transpose(0, 1), tg, ny, tl, blank=0, reduction="none", zero_infinity=True)
    return (l[ok] / tl[ok].clamp(min=1)).mean()


def greedy(lp, ny):
    p = lp.argmax(-1)
    out = []
    for i in range(p.shape[0]):
        s = p[i, :ny[i]].tolist(); r, prev = [], 0
        for c in s:
            if c != prev and c != 0:
                r.append(c)
            prev = c
        out.append(r)
    return out


def per(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            c = d[j]; d[j] = min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1])); p = c
    return d[len(b)] / max(1, len(a))


def load(dev):
    s = torch.load(OUT, map_location=dev, weights_only=False)
    m = PhoneCTC().to(dev).eval(); m.load_state_dict(s["model"])
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=24)
    a = ap.parse_args()
    dev = torch.device(a.dev)
    from soma_flow.training.legacy_train_v2 import ROOT
    base = torch.load(os.path.join(CK, "base_v6a.pt"), map_location="cpu", weights_only=False)
    mnorm = tuple(t.to(dev) for t in base["mnorm"]); bnorm = tuple(t.to(dev) for t in base["bnorm"])
    body = {k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(ROOT, "body_vectors.json"))).items()}
    rows = [r for r in load_rows() if r["spk"] in body]
    try:
        from soma_flow.training.legacy_train_kspon import kspon_rows
        from soma_flow.data.audio_spec import COLLOQ_DIR as KS
        kb = json.load(open(os.path.join(KS, "body_vectors.json")))
        body.update({k: np.array(v, np.float32) for k, v in kb.items()})
        rows += [r for r in kspon_rows() if r["spk"] in body]
    except Exception as e:
        print("구어 데이터 없음:", repr(e)[:100])
    rows = [r for r in rows if r["nf"] < 900]
    random.Random(0).shuffle(rows)
    val, tr = rows[:300], rows[300:]
    print(f"학습 {len(tr)} · 검증 {len(val)}", flush=True)
    M = PhoneCTC().to(dev)
    opt = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        b = random.sample(tr, a.bs)
        ids, pos, x, pz, vu, nx, ny, fpad, *_ = collate(b, mnorm, body, bnorm, dev)
        if random.random() < 0.5:                        # 16kHz 녹음처럼 위 대역이 비어도 읽게
            x = x.clone(); x[..., 95:] = 0
        x = x + 0.1 * torch.randn_like(x) * (torch.rand(x.shape[0], 1, 1, device=dev) < 0.5)   # 덜 깨끗한 멜도
        loss = ctc_loss(M, x, ids, nx, ny)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step(); sched.step()
        if step % 500 == 0:
            print(json.dumps(dict(step=step, ctc=round(loss.item(), 4), sps=round(500 / (time.time() - t0), 1))), flush=True)
            t0 = time.time()
        if step % 5000 == 0 or step == a.steps:
            M.eval(); P = []
            with torch.no_grad():
                for k in range(0, len(val), 16):
                    b = val[k:k + 16]
                    ids, pos, x, pz, vu, nx, ny, fpad, *_ = collate(b, mnorm, body, bnorm, dev)
                    hyp = greedy(M(x), ny)
                    tg, tl = targets(ids, nx); o = 0
                    for i, n in enumerate(tl.tolist()):
                        P.append(per(tg[o:o + n].tolist(), hyp[i])); o += n
            M.train()
            print(json.dumps(dict(step=step, val_per=round(float(np.mean(P)), 4))), flush=True)
            torch.save(dict(model=M.state_dict(), step=step, val_per=float(np.mean(P))), OUT)


if __name__ == "__main__":
    main()
