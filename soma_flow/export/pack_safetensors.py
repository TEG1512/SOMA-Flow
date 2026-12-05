"""SOMA Flow V8 — 나뉘어 있는 모델을 safetensors 파일 하나로 묶는다(추론용, 최적화 상태 제외).

  speaker.*  말하는 법 모델 Speaker8 (base_v8.pt 의 M, 운율 flow·몸·발성기관·음표 입구 포함)
  flow.*     통합 flow 쌍(PitchFlow + MelFlow, 말·노래 공유 본체) — flow2_joint_v8.pt (없으면 flow2_latest_v8.pt)
  sing.*     노래 전용 입구(cproj·cmix·loud·body·gemb·발성기관 입구) — 같은 flow 파일의 S
  vocoder.*  BigVGAN (flow 와 함께 이어 학습한 것) — bigvgan_ft_v8.pt
  norm.*     멜·몸 정규화, 조절값 평균·표준편차
  메타데이터: 각 부분의 설정(json), 단계 수, 출처 파일 이름, 발성기관 통계·물리 보정 등
사용: python -m soma_flow.export.pack_safetensors [--out checkpoints/soma_flow_v8.safetensors] [--allow-latest] [--infer-only] [--dtype fp32|bf16|fp16] [--vocoder-dtype same|fp32|bf16|fp16] [--check]
불러오기: soma_flow.export.pack_safetensors.load_packed(path) → dict(speaker=…, flow=…, sing=…, vocoder=…, norm=…, meta=…)"""
import argparse
import json
import os
import sys

import torch

from soma_flow.paths import CKPT_DIR, REPO_ROOT, SOMA_DATA_ROOT

VL = REPO_ROOT
CK = CKPT_DIR
OUT = os.path.join(CK, "soma_flow_v8.safetensors")

TRAIN_ONLY_HEADS = {
    "speaker": ("unit_enc.", "unit_dec.", "art_dec.", "prior."),
    "sing": ("grl.", "grl_cmix."),
}
DTYPE_MAP = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def _ld(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def _cast(v, dtype):
    t = v.detach().cpu()
    if dtype is not None and t.is_floating_point() and t.ndim > 0:
        t = t.to(dtype)
    return t.contiguous().clone()


def _flat(prefix, sd, out, dtype=None, drop_prefixes=()):
    dropped = []
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        if drop_prefixes and any(k.startswith(dp) for dp in drop_prefixes):
            dropped.append(f"{prefix}.{k}")
            continue
        out[f"{prefix}.{k}"] = _cast(v, dtype)
    return dropped


def pack(out=OUT, allow_latest=False, vocoder=None, gen="v8", infer_only=False, dtype="fp32", vocoder_dtype="same"):
    if dtype not in DTYPE_MAP:
        sys.exit(f"지원하지 않는 dtype: {dtype} (fp32|bf16|fp16)")
    voc_dtype_name = dtype if vocoder_dtype == "same" else vocoder_dtype
    if voc_dtype_name not in DTYPE_MAP:
        sys.exit(f"지원하지 않는 vocoder-dtype: {vocoder_dtype} (same|fp32|bf16|fp16)")
    dt = DTYPE_MAP[dtype]
    vdt = DTYPE_MAP[voc_dtype_name]

    base_p = os.path.join(CK, f"base_{gen}.pt")
    fj, fl = os.path.join(CK, f"flow2_joint_{gen}.pt"), os.path.join(CK, f"flow2_latest_{gen}.pt")
    flow_p = fj if os.path.exists(fj) else (fl if allow_latest else None)
    voc_p = vocoder or os.path.join(CK, f"bigvgan_ft_{gen}.pt")
    if flow_p is None or not os.path.exists(voc_p):
        sys.exit(f"아직 이어 학습 결과가 없습니다: {fj} / {voc_p}")
    b, f, v = _ld(base_p), _ld(flow_p), _ld(voc_p)
    T, dropped = {}, []
    dropped += _flat("speaker", b["M"], T, dtype=dt,
                     drop_prefixes=TRAIN_ONLY_HEADS["speaker"] if infer_only else ())
    _flat("flow", f["P"], T, dtype=dt)
    if f.get("S"):
        dropped += _flat("sing", f["S"], T, dtype=dt,
                         drop_prefixes=TRAIN_ONLY_HEADS["sing"] if infer_only else ())
    _flat("vocoder", v["G"] if "G" in v else v, T, dtype=vdt)
    for n, t in (("mel_mean", b["mnorm"][0]), ("mel_std", b["mnorm"][1]), ("body_mean", b["bnorm"][0]),
                 ("body_std", b["bnorm"][1]), ("ctl_mean", b["ctl_mean"]), ("ctl_std", b["ctl_std"])):
        T[f"norm.{n}"] = torch.as_tensor(t).float().cpu().contiguous()
    plain = {k: b[k] for k in ("arch", "step", "ctl_keys", "ctx_model", "has_ctl", "has_ctx", "nv_tokens", "emo7", "ipa",
                                "unit_w", "units", "langs") if k in b}
    meta = {"format": f"soma_flow_{gen}", "speaker_cfg": json.dumps(b.get("cfg", {})), "speaker_info": json.dumps(plain, ensure_ascii=False),
            "flow_step": str(f.get("step")), "joint_steps": str(f.get("joint_steps", 0)), "vocoder_step": str(v.get("step")),
            "sources": json.dumps([os.path.basename(p) for p in (base_p, flow_p, voc_p)]),
            "has_sing": str(bool(f.get("S"))),
            "infer_only": str(bool(infer_only)), "dtype": dtype, "vocoder_dtype": voc_dtype_name,
            "dropped_keys": json.dumps(sorted(dropped))}
    if b.get("cfg", {}).get("v8"):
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
    drop_info = f" · 제외 헤드 {len(dropped)}텐서" if dropped else ""
    print(f"만듦: {out} · 텐서 {len(T)}개 · 파라미터 {n / 1e6:.2f}M · {os.path.getsize(out) / 2**20:.1f}MB · dtype={dtype}/voc={voc_dtype_name}{drop_info} · 출처 {meta['sources']}", flush=True)
    return out, (b, f, v)


def load_packed(path=OUT, cast_fp32=False):
    from safetensors import safe_open
    out = dict(speaker={}, flow={}, sing={}, vocoder={}, norm={})
    with safe_open(path, "pt") as fh:
        meta = fh.metadata()
        for k in fh.keys():
            p, rest = k.split(".", 1)
            t = fh.get_tensor(k)
            if cast_fp32 and t.is_floating_point() and t.dtype != torch.float32:
                t = t.float()
            out.setdefault(p, {})[rest] = t
    out["meta"] = meta
    return out


def check(path, src, infer_only=False, dtype="fp32", vocoder_dtype="same"):
    """다시 읽어 원본 체크포인트(지정 dtype 변환 기준)와 텐서가 비트 단위로 같은지 + 모델에 실제로 넣어 보기"""
    b, f, v = src
    d = load_packed(path)
    dt = DTYPE_MAP[dtype]
    vdt = DTYPE_MAP[dtype if vocoder_dtype == "same" else vocoder_dtype]
    spk_drop = TRAIN_ONLY_HEADS["speaker"] if infer_only else ()
    sing_drop = TRAIN_ONLY_HEADS["sing"] if infer_only else ()

    bad = []
    for k, t in b["M"].items():
        if not torch.is_tensor(t):
            continue
        if spk_drop and any(k.startswith(dp) for dp in spk_drop):
            if k in d["speaker"]:
                bad.append(f"speaker.{k}(should_drop)")
            continue
        if k not in d["speaker"] or not torch.equal(_cast(t, dt), d["speaker"][k]):
            bad.append(f"speaker.{k}")
    bad += [f"flow.{k}" for k, t in f["P"].items()
            if torch.is_tensor(t) and (k not in d["flow"] or not torch.equal(_cast(t, dt), d["flow"][k]))]
    if f.get("S"):
        for k, t in f["S"].items():
            if not torch.is_tensor(t):
                continue
            if sing_drop and any(k.startswith(dp) for dp in sing_drop):
                if k in d["sing"]:
                    bad.append(f"sing.{k}(should_drop)")
                continue
            if k not in d["sing"] or not torch.equal(_cast(t, dt), d["sing"][k]):
                bad.append(f"sing.{k}")
    G = v["G"] if "G" in v else v
    bad += [f"vocoder.{k}" for k, t in G.items()
            if torch.is_tensor(t) and (k not in d["vocoder"] or not torch.equal(_cast(t, vdt), d["vocoder"][k]))]

    sys.path.insert(0, VL)
    from soma_flow.models.speaker_core import Speaker7, make_flowpair
    cfg = json.loads(d["meta"]["speaker_cfg"])
    if cfg.get("v8"):
        from soma_flow.models.speaker import Speaker8 as Speaker7
    M = Speaker7(**cfg)
    inc = M.load_state_dict(d["speaker"], strict=not infer_only)
    if inc.unexpected_keys:
        bad += [f"unexpected:{k}" for k in inc.unexpected_keys]
    if infer_only:
        unexpected_miss = [k for k in inc.missing_keys if not any(k.startswith(dp) for dp in spk_drop)]
        bad += [f"missing:{k}" for k in unexpected_miss]
    P = make_flowpair(M.d)
    P.load_state_dict(d["flow"])
    print(f"점검: 원본과 다른 텐서 {len(bad)}개 · Speaker7·FlowPair 불러오기 성공 (누락 {len(inc.missing_keys)}개) · 노래 입구 {len(d['sing'])}개 · 보코더 {len(d['vocoder'])}개", flush=True)
    return not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--allow-latest", action="store_true", help="이어 학습 전 flow(flow2_latest_v8)로도 묶기(시험용)")
    ap.add_argument("--vocoder", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gen", default="v8")
    ap.add_argument("--infer-only", action="store_true", help="추론에 쓰지 않는 학습용 보조 헤드(unit_enc/dec, art_dec, prior, grl) 제외")
    ap.add_argument("--dtype", default="fp32", choices=list(DTYPE_MAP), help="저장 정밀도 (speaker/flow/sing)")
    ap.add_argument("--vocoder-dtype", default="same", choices=["same"] + list(DTYPE_MAP), help="보코더 저장 정밀도 (기본 same)")
    a = ap.parse_args()
    if a.out != OUT:
        out = a.out
    elif a.gen == "v8" and not a.infer_only and a.dtype == "fp32" and a.vocoder_dtype == "same":
        out = OUT
    else:
        sfx = ""
        if a.infer_only:
            sfx += "_infer"
        if a.dtype != "fp32":
            sfx += f"_{a.dtype}"
        if a.vocoder_dtype not in ("same", a.dtype):
            sfx += f"_voc{a.vocoder_dtype}"
        out = os.path.join(CK, f"soma_flow_{a.gen}{sfx}.safetensors")
    p, src = pack(out, a.allow_latest, a.vocoder, a.gen, infer_only=a.infer_only, dtype=a.dtype, vocoder_dtype=a.vocoder_dtype)
    if a.check and not check(p, src, infer_only=a.infer_only, dtype=a.dtype, vocoder_dtype=a.vocoder_dtype):
        sys.exit(1)
