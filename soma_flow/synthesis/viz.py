"""노래 커버 실시간 시각화용 신호 기록. LUNA_VIZ=<파일.jsonl> 일 때만 켜진다(꺼져 있으면 아무 비용 없음).
SingVC 에 forward hook 을 걸어 flow 단계마다 실제 활성값을 잰다 → VoiceLab Studio 커버 탭이 읽어 그림으로 보여 준다.

기록하는 것(창 하나 = 변환 단위, 기본 6초마다 한 줄)
  inputs : 원곡 멜(입력) · f0(원곡/소마 키) · 크기 · 발음 특징 채널 세기
  steps  : flow 단계마다 [블록 12개 평균 활성(b) · 어텐션(att) · FFN(ffn) · AdaLN 게이트(gate) · 입력 분기 7개(br) · |x| · |v|]
  nodes  : 단계 몇 개에서 블록마다 채널 48개 활성(신경망 노드 그림)
  snaps  : 잡음 → 멜로 바뀌어 가는 x 스냅샷
  out    : 생성 멜"""
import json
import os
import time

import numpy as np
import torch

NODES = 48
BR_KEYS = ("cproj", "inp", "f0p", "loud", "cmix", "temb", "gemb")


def _path():
    return os.environ.get("LUNA_VIZ")


def q(a, rows=None, cols=None):
    """2D(또는 1D) 배열 → {lo, hi, w, h, v: 0~99 정수 리스트} (작게)"""
    a = np.asarray(a, np.float32)
    if a.ndim == 1:
        a = a[None]
    if rows and a.shape[0] > rows:
        idx = np.linspace(0, a.shape[0] - 1, rows).astype(int)
        a = a[idx]
    if cols and a.shape[1] > cols:
        k = a.shape[1] // cols
        a = a[:, :k * cols].reshape(a.shape[0], cols, k).mean(2)
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    v = np.round((a - lo) / max(hi - lo, 1e-6) * 99).astype(int)
    return dict(lo=round(lo, 4), hi=round(hi, 4), h=int(a.shape[0]), w=int(a.shape[1]), v=v.ravel().tolist())


class _Viz:
    def __init__(self):
        self.ctx = {}
        self.rec = None

    @property
    def on(self):
        return bool(_path())

    def emit(self, **e):
        p = _path()
        if not p:
            return
        e["ts"] = round(time.time(), 2)
        try:
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def attach(self, model):
        """SingVC 와 내부 서브모듈(입력 분기 7개 + 블록별 어텐션·FFN·AdaLN 게이트)에 hook. 한 번만."""
        if not self.on or getattr(model, "_viz_on", False):
            return
        model._viz_on = True
        d = model.d
        idx = torch.linspace(0, d - 1, NODES).long()
        blk, att, ffn, gate, br = {}, {}, {}, {}, {}

        def _br_hook(name):
            def h(m, inp, out):
                if self.rec is not None:
                    t = out[0] if isinstance(out, tuple) else out
                    br[name] = round(float(t.detach().float().abs().mean()), 4)
            return h

        for nm in BR_KEYS:
            if hasattr(model, nm):
                getattr(model, nm).register_forward_hook(_br_hook(nm))

        def bh(i):
            def h(m, inp, out):
                if self.rec is not None:
                    o = out.detach().float()[0]                  # (T,d)
                    blk[i] = o.abs().mean(0)                     # 채널별 세기
            return h

        def ah(i):
            def h(m, inp, out):
                if self.rec is not None:
                    a = out[0] if isinstance(out, tuple) else out
                    att[i] = round(float(a.detach().float().abs().mean()), 4)
            return h

        def fh(i):
            def h(m, inp, out):
                if self.rec is not None:
                    ffn[i] = round(float(out.detach().float().abs().mean()), 4)
            return h

        def gh(i):
            def h(m, inp, out):
                if self.rec is not None:
                    _, _, g1, _, _, g2 = out.detach().float().chunk(6, -1)
                    gate[i] = round(float((g1.abs().mean() + g2.abs().mean()) * 0.5), 4)
            return h

        for i, b in enumerate(model.blocks):
            b.register_forward_hook(bh(i))
            if hasattr(b, "att"):
                b.att.register_forward_hook(ah(i))
            if hasattr(b, "c2"):
                b.c2.register_forward_hook(fh(i))
            if hasattr(b, "ada"):
                b.ada.register_forward_hook(gh(i))

        def top(m, args, out):
            r = self.rec
            if r is None:
                return
            xt, t = args[0].detach().float()[0], float(args[1].reshape(-1)[0])
            v = out.detach().float()[0]
            k = len(r["steps"])
            nb = len(model.blocks)
            bs = [round(float(blk[i].mean()), 4) for i in range(nb) if i in blk]
            atts = [att.get(i, 0.0) for i in range(nb)]
            ffns = [ffn.get(i, 0.0) for i in range(nb)]
            gates = [gate.get(i, 0.0) for i in range(nb)]
            brs = {nm: br.get(nm, 0.0) for nm in BR_KEYS if nm in br}
            r["steps"].append(dict(t=round(t, 3), x=round(float(xt.abs().mean()), 4), v=round(float(v.abs().mean()), 4),
                                   b=bs, att=atts, ffn=ffns, gate=gates, br=brs))
            if k % 4 == 0 or k == 31:
                r["nodes"].append(dict(t=round(t, 3), n=[[round(float(x), 3) for x in blk[i][idx.to(blk[i].device)].tolist()]
                                                         for i in range(nb) if i in blk]))
            if k % 5 == 0 or k == 31:
                r["snaps"].append(dict(t=round(t, 3), m=q(xt.T.cpu().numpy(), 32, 64)))

        model.register_forward_hook(top)

    def begin(self, **info):
        if self.on:
            self.rec = dict(steps=[], nodes=[], snaps=[], **info)

    def end(self, mel_in=None, mel_out=None, f0=None, key=0., cont=None):
        if not self.on or self.rec is None:
            return
        r, self.rec = self.rec, None
        e = dict(type="window", **self.ctx, **r)
        if mel_in is not None:
            e["mel_in"] = q(np.asarray(mel_in, np.float32).T, 48, 120)
            lm = np.asarray(mel_in, np.float32)
            e["loud"] = q(np.log(np.exp(2 * lm).mean(1) + 1e-9), None, 120)
        if mel_out is not None:
            mo = mel_out.detach().float().cpu().numpy() if torch.is_tensor(mel_out) else np.asarray(mel_out)
            e["mel_out"] = q(mo, 48, 120)
        if f0 is not None:
            f = np.asarray(f0, np.float32)
            k = max(1, len(f) // 160)
            f = f[:len(f) // k * k].reshape(-1, k).max(1)
            e["f0"] = [round(float(x), 1) for x in f]
            e["key"] = key
        if cont is not None:
            c = np.abs(np.asarray(cont, np.float32))
            e["cont"] = [round(float(x), 3) for x in c.mean(0)[:32]]
        self.emit(**e)


V = _Viz()
