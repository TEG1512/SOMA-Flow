"""문장 의미(문맥) 임베딩: 다국어 문장 인코더(intfloat/multilingual-e5-small, 384차원)로 모든 학습 문장의 뜻을 미리 계산.
말하는 법 모델이 '무슨 말인지'(질문·감탄·놀람·비꼼·달램 …)를 알고 억양·강세·감정 기복을 정하게 한다(train_v6 --ctx).
앞 문장 문맥: 방송 정제(stream)·구어처럼 같은 녹음에서 바로 앞 조각이 있으면 그 문장도 함께 넣는다.

출력: $SOMA_DATA_ROOT/v6_ctl\\ctx.npz  (texts, emb float16 (N,384)) · 이어서 실행 가능(새 문장만 계산)
사용: python -m soma_flow.models.context_embed [--dev cuda:0]
합성: from soma_flow.models.context_embed import Encoder; Encoder(dev).encode(["문장"])"""
import argparse
import os
from soma_flow.paths import SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import re

import numpy as np
import torch
import os

from soma_flow.data.audio_spec import COLLOQ_DIR, MULTI_DIR, SPEECH_DIR

OUT = os.path.join(SOMA_DATA_ROOT, r"v6_ctl\ctx.npz")
MODEL = "intfloat/multilingual-e5-small"
DIM = 384
MANS = [os.path.join(SPEECH_DIR, "manifest.jsonl"), os.path.join(COLLOQ_DIR, "manifest.jsonl"), os.path.join(SOMA_DATA_ROOT, r"v6_mel\stream\manifest.jsonl"),
        os.path.join(SOMA_DATA_ROOT, r"v6_mel\manifest.jsonl"), os.path.join(SOMA_DATA_ROOT, r"v6_mel\aug\manifest.jsonl"), os.path.join(SOMA_DATA_ROOT, r"v6_mel\aug_low\manifest.jsonl"),
        os.path.join(SOMA_DATA_ROOT, r"v6_mel\soma_self\manifest.jsonl"), os.path.join(MULTI_DIR, "manifest.jsonl"), os.path.join(SOMA_DATA_ROOT, r"emotion_talk\manifest.jsonl")]
_TAG = re.compile(r"\[[^\]]+\]|<[a-z]+>")


def clean(t):
    return re.sub(r"\s+", " ", _TAG.sub(" ", t or "")).strip()


class Encoder:
    def __init__(self, dev="cuda:0"):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.m = AutoModel.from_pretrained(MODEL).to(dev).eval().half()
        self.dev = dev

    @torch.no_grad()
    def encode(self, texts, bs=256):
        out = []
        for i in range(0, len(texts), bs):
            b = ["query: " + clean(t) for t in texts[i:i + bs]]
            x = self.tok(b, padding=True, truncation=True, max_length=96, return_tensors="pt").to(self.dev)
            h = self.m(**x).last_hidden_state
            m = x["attention_mask"][..., None].to(h.dtype)
            e = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16))
        return np.concatenate(out) if out else np.zeros((0, DIM), np.float16)


def load():
    if not os.path.exists(OUT):
        return {}
    d = np.load(OUT, allow_pickle=False)
    return dict(zip(d["texts"].tolist(), d["emb"]))


def prev_map(rows):
    """같은 녹음의 바로 앞 조각 문장 {id: 앞 문장}. stream id: stream/<rec>_<chunk>_<cs>"""
    out, by = {}, {}
    for r in rows:
        m = re.match(r"stream/([A-Za-z0-9]+_\d+)_(\d+)_(\d+)", r.get("id", ""))
        if m:
            by.setdefault(m.group(1), []).append((int(m.group(2)) * 100000 + int(m.group(3)), r))
    for k, v in by.items():
        v.sort(key=lambda x: x[0])
        for (ta, a), (tb, b) in zip(v[:-1], v[1:]):
            if 0 < tb - ta < 1500:                         # 15초 안쪽으로 이어진 조각만
                out[b["id"]] = a["text"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    a = ap.parse_args()
    have = load()
    texts, rows = [], []
    for p in MANS:
        if os.path.exists(p):
            for l in open(p, encoding="utf-8"):
                r = json.loads(l); rows.append(r); texts.append(r.get("text", ""))
    pm = prev_map(rows)
    texts += list(pm.values())
    new = [t for t in dict.fromkeys(texts) if t and t not in have]
    print(f"문장 {len(set(texts))}개 · 새로 {len(new)}개 · 앞 문장 이어짐 {len(pm)}개", flush=True)
    if new:
        enc = Encoder(a.dev)
        E = enc.encode(new)
        have.update(zip(new, E))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    ks = list(have)
    np.savez(OUT + ".tmp.npz", texts=np.array(ks), emb=np.stack([have[k] for k in ks]).astype(np.float16))
    os.replace(OUT + ".tmp.npz", OUT)
    json.dump(pm, open(OUT.replace(".npz", "_prev.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("저장:", OUT, len(ks), flush=True)


if __name__ == "__main__":
    main()
