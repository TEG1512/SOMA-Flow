"""SOMA Flow V8 — 나뉘어 있는 모델을 safetensors 파일 하나로 묶는다(추론용, 최적화 상태 제외).

  speaker.*  말하는 법 모델 Speaker8 (base_v8.pt 의 M, 운율 flow·몸·발성기관·음표 입구 포함)
  flow.*     통합 flow 쌍(PitchFlow + MelFlow, 말·노래 공유 본체) — flow2_joint_v8.pt (없으면 flow2_latest_v8.pt)
  sing.*     노래 전용 입구(cproj·cmix·loud·body·gemb·발성기관 입구) — 같은 flow 파일의 S
  vocoder.*  BigVGAN (flow 와 함께 이어 학습한 것) — bigvgan_ft_v8.pt
  norm.*     멜·몸 정규화, 조절값 평균·표준편차
  메타데이터: 각 부분의 설정(json), 단계 수, 출처 파일 이름, 발성기관 통계·물리 보정·기준 앵커 등
사용: python -m soma_flow.export.pack_safetensors [--out checkpoints/soma_flow_v8.safetensors] [--allow-latest] [--check]
불러오기: soma_flow.export.pack_safetensors.load_packed(path) → dict(speaker=…, flow=…, sing=…, vocoder=…, norm=…, meta=…)"""
import argparse
import os
from soma_flow.paths import REPO_ROOT, CKPT_DIR, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import hashlib
import json
import os
import sys

import torch
import os

VL = REPO_ROOT
CK = CKPT_DIR
OUT = os.path.join(CK, "soma_flow_v8.safetensors")


def _ld(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def _flat(prefix, sd, out):
    for k, v in sd.items():
        if torch.is_tensor(v):
            out[f"{prefix}.{k}"] = v.detach().cpu().contiguous().clone()


def pack(out=OUT, allow_latest=False, vocoder=None, gen="v8"):
    base_p = os.path.join(CK, f"base_{gen}.pt")
    fj, fl = os.path.join(CK, f"flow2_joint_{gen}.pt"), os.path.join(CK, f"flow2_latest_{gen}.pt")
    flow_p = fj if os.path.exists(fj) else (fl if allow_latest else None)
    voc_p = vocoder or os.path.join(CK, f"bigvgan_ft_{gen}.pt")
    if flow_p is None or not os.path.exists(voc_p):
        sys.exit(f"아직 이어 학습 결과가 없습니다: {fj} / {voc_p}")
    b, f, v = _ld(base_p), _ld(flow_p), _ld(voc_p)
    T = {}
    _flat("speaker", b["M"], T)
    _flat("flow", f["P"], T)
    if f.get("S"):
        _flat("sing", f["S"], T)
    _flat("vocoder", v["G"] if "G" in v else v, T)
    for n, t in (("mel_mean", b["mnorm"][0]), ("mel_std", b["mnorm"][1]), ("body_mean", b["bnorm"][0]),
                 ("body_std", b["bnorm"][1]), ("ctl_mean", b["ctl_mean"]), ("ctl_std", b["ctl_std"])):
        T[f"norm.{n}"] = torch.as_tensor(t).float().cpu().contiguous()
    plain = {k: b[k] for k in ("arch", "step", "ctl_keys", "ctx_model", "has_ctl", "has_ctx", "nv_tokens", "emo7", "ipa",
                                "unit_w", "units", "langs") if k in b}
    meta = {"format": f"soma_flow_{gen}", "speaker_cfg": json.dumps(b.get("cfg", {})), "speaker_info": json.dumps(plain, ensure_ascii=False),
            "flow_step": str(f.get("step")), "joint_steps": str(f.get("joint_steps", 0)), "vocoder_step": str(v.get("step")),
            "sources": json.dumps([os.path.basename(p) for p in (base_p, flow_p, voc_p)]),
            "has_sing": str(bool(f.get("S")))}
    if b.get("cfg", {}).get("v8"):                     # V8: 발성 기관 정규화·물리 보정·소마 앵커도 같이(없으면 합성 때 입구가 꺼짐)
        ad = os.path.join(SOMA_DATA_ROOT, "artic_v8")
        for nm, fn in (("artic_stats", "stats.json"), ("artic_phys_calib", "phys_calib.json"), ("artic_soma_anchor", "soma_artic.json")):
            fp = os.path.join(ad, fn)
            if os.path.exists(fp):
                meta[nm] = open(fp, encoding="utf-8").read()
    from safetensors.torch import save_file
    tmp = out + ".tmp"
    save_file(T, tmp, metadata=meta)
    os.replace(tmp, out)
    n = sum(t.numel() for t in T.values())
    print(f"만듦: {out} · 텐서 {len(T)}개 · 파라미터 {n / 1e6:.1f}M · {os.path.getsize(out) / 2**20:.0f}MB · 출처 {meta['sources']}", flush=True)
    return out, (b, f, v)


def load_packed(path=OUT):
    from safetensors import safe_open
    out = dict(speaker={}, flow={}, sing={}, vocoder={}, norm={})
    with safe_open(path, "pt") as fh:
        meta = fh.metadata()
        for k in fh.keys():
            p, rest = k.split(".", 1)
            out[p][rest] = fh.get_tensor(k)
    out["meta"] = meta
    return out


def check(path, src):
    """다시 읽어 원본 체크포인트와 텐서가 비트 단위로 같은지 + 모델에 실제로 넣어 보기"""
    b, f, v = src
    d = load_packed(path)
    bad = [k for k, t in b["M"].items() if torch.is_tensor(t) and not torch.equal(t.cpu(), d["speaker"][k])]
    bad += [k for k, t in f["P"].items() if torch.is_tensor(t) and not torch.equal(t.cpu(), d["flow"][k])]
    G = v["G"] if "G" in v else v
    bad += [k for k, t in G.items() if torch.is_tensor(t) and not torch.equal(t.cpu(), d["vocoder"][k])]
    sys.path.insert(0, VL)
    from soma_flow.models.speaker_core import Speaker7, make_flowpair
    cfg = json.loads(d["meta"]["speaker_cfg"])
    if cfg.get("v8"):
        from soma_flow.models.speaker import Speaker8 as Speaker7
    M = Speaker7(**cfg)
    M.load_state_dict(d["speaker"])
    P = make_flowpair(M.d)
    P.load_state_dict(d["flow"])
    print(f"점검: 원본과 다른 텐서 {len(bad)}개 · Speaker7·FlowPair 불러오기 성공 · 노래 입구 {len(d['sing'])}개 · 보코더 {len(d['vocoder'])}개", flush=True)
    return not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--allow-latest", action="store_true", help="이어 학습 전 flow(flow2_latest_v8)로도 묶기(시험용)")
    ap.add_argument("--vocoder", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gen", default="v8")
    a = ap.parse_args()
    out = a.out if a.out != OUT or a.gen == "v8" else os.path.join(CK, f"soma_flow_{a.gen}.safetensors")
    p, src = pack(out, a.allow_latest, a.vocoder, a.gen)
    if a.check and not check(p, src):
        sys.exit(1)
