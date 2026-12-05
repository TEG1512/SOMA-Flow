"""V8 발성 기관 입구 인과 개입 시험 — "기관 상수 하나를 바꾸면 소리가 정말 그 방향으로만 움직이는가".

설계
  · 기본(--baseline center --scale clip): 학습 데이터 평균 몸 벡터(bnorm[0], z=0) + 문장 상수 실제 평균(clip_mean_z) + 음역 고정 해제(register_on=False)
    - --scale clip(기본): 학습 데이터 문장 상수(clip_const)의 실제 표준편차(clip_std_z) 단위 δ ∈ {−2,−1,0,+1,+2} σ (약 95% 실제 분포 구간)
    - --scale frame: 기존 프레임 표준편차(stats.json) 단위
  · 예전 재현(--baseline soma --scale frame): 소마 몸 벡터 + 소마 앵커 + 음역 고정(285Hz)
  · 같은 문장·같은 시드로 합성 → 학습 데이터와 똑같은 추정기(artic.from_audio)로 다시 잰다
  · 지표
      반응 행렬 R[i,j] = 개입 i(1σ) 에 대한 측정 j 의 기울기(σ/σ)   대각 = 제어력(1 이면 완벽 추종)
      단조성      = 대각 채널이 δ 순서대로 움직인 비율(스피어만 ρ)
      직교성      = |대각| / (|대각| + 비대각 |R| 합)               1 에 가까울수록 다른 기관을 건드리지 않음
      무력화 대조  = 기관 입력을 끈 합성 대비 기준점(δ=0) 차이
      품질 유지    = UTMOS·CER (soma_flow.evaluation.judge.judge) 의 δ=0 대비 변화
  · 판정: 대각 ≥ 0.3 · ρ ≥ 0.9 · 직교성 ≥ 0.5 · CER 증가 ≤ 3%p · MOS 하락 ≤ 0.3 인 채널을 '제어 가능'으로
사용: python -m soma_flow.evaluation.causal_intervention [--gen v8] [--baseline center|soma] [--scale clip|frame] [--dev cuda:0] [--judge-dev cuda:1] [--deltas -2,-1,0,1,2]
결과: center+clip  → causal8_clip_report.{json,md} · samples/causal8_clip/*.wav
      center+frame → causal8_center_report.{json,md} · samples/causal8_center/*.wav
      soma         → causal8_report.{json,md} · samples/causal8/*.wav"""
import argparse
import json
import os
import sys
import time

import numpy as np

from soma_flow.paths import REPO_ROOT, workdir

HERE = workdir("v8")
sys.path.insert(0, REPO_ROOT)
from soma_flow.articulatory import features as AR

NAMES = ["성도 길이(vtl)", "H1−H2(성대 열림)", "음원 기울기(tilt)", "숨 섞임(aper)", "비강(nasal)"]
TEXTS = ["안녕하세요, 오늘도 같이 놀아요.", "아 에 이 오 우, 천천히 말해 볼게요.", "오늘 날씨가 정말 좋네요!"]
PASS = dict(diag=0.3, rho=0.9, ortho=0.5, cer_up=0.03, mos_down=0.3)


def _spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="v8")
    ap.add_argument("--baseline", default="center", choices=["center", "soma"],
                    help="center = 평균 몸 벡터(bnorm[0]) + 음역 고정 해제(기본) · soma = 소마 몸 + 소마 앵커 + 음역 고정")
    ap.add_argument("--scale", default="clip", choices=["clip", "frame"],
                    help="clip = 학습 데이터 문장 상수(clip_const) 실제 표준편차·평균 단위(기본, ±2σ ≈ 95% 분포) · frame = 프레임 표준편차 단위")
    ap.add_argument("--register", default="auto", choices=["auto", "on", "off"],
                    help="auto = center 는 off, soma 는 on")
    ap.add_argument("--out-tag", default=None, help="출력 파일 꼬리표(기본: center+clip → _clip, center+frame → _center, soma → 빈 문자열)")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--judge-dev", default="cuda:1")
    ap.add_argument("--deltas", default="-2,-1,0,1,2")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--reuse-wav", action="store_true", help="이미 저장된 wav 를 다시 합성하지 않고 측정·채점만 수행")
    a = ap.parse_args()
    ds = [float(x) for x in a.deltas.split(",")]
    if 0.0 not in ds:
        ds = sorted(ds + [0.0])
    reg_on = (a.baseline == "soma") if a.register == "auto" else (a.register == "on")
    if a.out_tag is None:
        tag_suf = ("_clip" if a.scale == "clip" else "_center") if a.baseline == "center" else ""
    else:
        tag_suf = f"_{a.out_tag}" if a.out_tag else ""

    clip_stats_p = os.path.join(AR.OUT, "clip_stats.json")
    clip_stats = json.load(open(clip_stats_p, encoding="utf-8")) if os.path.exists(clip_stats_p) else None
    if a.scale == "clip":
        if clip_stats is None:
            raise SystemExit(f"문장 상수 통계 파일이 없습니다: {clip_stats_p}")
        step_scale = np.asarray(clip_stats["clip_std_z"], np.float32)
        clip_mean_z = np.asarray(clip_stats["clip_mean_z"], np.float32)
    else:
        step_scale = np.ones(5, np.float32)
        clip_mean_z = np.zeros(5, np.float32)

    N = None
    if not a.reuse_wav:
        from soma_flow.synthesis.voice_service import Neural
        N = Neural()
        N.load(a.dev, a.gen)
        if not hasattr(N.v.M, "artic"):
            raise SystemExit(f"세대 {a.gen!r} 모델에 발성 기관 입구(artic)가 없습니다 — V8 체크포인트인지 확인해 주세요")
    if a.baseline == "center":
        anc = clip_mean_z.copy() if a.scale == "clip" else np.zeros(5, np.float32)
    else:
        from soma_flow.articulatory.physics_bridge import soma_anchor
        anc = soma_anchor()
        anc = np.zeros(5, np.float32) if anc is None else anc
    sd = os.path.join(HERE, "samples", f"causal8{tag_suf}"); os.makedirs(sd, exist_ok=True)
    import soundfile as sf

    def synth(body, text):
        import torch
        torch.manual_seed(a.seed)
        opt = dict(text=text, body=body, seed=a.seed, split=False, register_on=reg_on)
        if reg_on and a.baseline == "soma":
            opt["register_hz"] = 285.0
        w, f0v, _info = N.render(opt)
        return w, f0v

    st = AR._stats()
    mean_arr = np.asarray(st["mean"], np.float64)
    std_arr = np.asarray(st["std"], np.float64)

    def meas(w):
        z = AR.from_audio(w)
        c = AR.clip_const(z).astype(np.float32)
        # H1−H2: 고음 가드가 무효(원값 0)로 둔 프레임은 norm() 이 −mean/std 로 바꿔 넣는다 → 빼고 중앙값
        raw4 = z[:, 4] * std_arr[4] + mean_arr[4]
        v = (z[:, 9] > .5) & (z[:, 0] != 0) & (np.abs(raw4) > 1e-3)
        c[AR.CLIP.index(4)] = float(np.median(z[v, 4])) if v.sum() >= 5 else np.nan
        # 성도 길이(cm) 및 F1~F3(Hz) 부가 측정
        raw = z * std_arr + mean_arr
        vf = (z[:, 9] > .5) & (z[:, 0] != 0)
        fm = [float(np.exp(np.median(raw[vf, k]))) if vf.sum() >= 5 else np.nan for k in (1, 2, 3)]
        return c, fm

    t0 = time.time()
    waves, texts, keys = [], [], []
    M = np.zeros((5, len(ds), len(TEXTS), 5), np.float32)        # 개입 i, δ, 문장, 측정 j
    FM = np.full((len(ds), len(TEXTS), 3), np.nan, np.float64)  # 성도 길이 개입 시 F1~F3(Hz)
    F0M = np.full((5, len(ds), len(TEXTS)), np.nan, np.float64) # 개입별 유성 F0 중앙값(Hz)
    for k, text in enumerate(TEXTS):
        for i in range(5):
            for di, d in enumerate(ds):
                if d == 0 and i > 0:
                    M[i, di, k] = M[0, ds.index(0.0), k]
                    F0M[i, di, k] = F0M[0, ds.index(0.0), k]
                    continue
                delta = [0.0] * 5; delta[i] = d * float(step_scale[i])
                tag = f"t{k}_c{i}_d{d:+.0f}"
                wp = os.path.join(sd, tag + ".wav")
                if a.reuse_wav:
                    w, _sr = sf.read(wp, dtype="float32")
                    import pyworld as pw
                    f0v, _ = pw.harvest(w.astype(np.float64), 44100, f0_floor=60, f0_ceil=1000, frame_period=512 / 44100 * 1000)
                else:
                    w, f0v = synth(dict(mode="artic", baseline=a.baseline, const=(anc + np.array(delta, np.float32)).tolist()), text)
                    sf.write(wp, w, 44100)
                c, fm = meas(w)
                M[i, di, k] = c
                if i == 0:
                    FM[di, k] = fm
                if f0v is not None:
                    vf0 = f0v[f0v > 30]
                    if len(vf0) >= 5:
                        F0M[i, di, k] = float(np.median(vf0))
                waves.append(w); texts.append(text); keys.append((k, i, d))
        off_mode = "center" if a.baseline == "center" else "soma"
        off_p = os.path.join(sd, f"t{k}_off.wav")
        if a.reuse_wav:
            w, _sr = sf.read(off_p, dtype="float32")
        else:
            w, _ = synth(dict(mode=off_mode), text)                       # 기관 입력 끔 대조
            sf.write(off_p, w, 44100)
        waves.append(w); texts.append(text); keys.append((k, -1, None))
        print(f"  문장 {k + 1}/{len(TEXTS)} 합성·측정 끝 ({time.time() - t0:.0f}s)", flush=True)

    dsa = np.array(ds)
    R = np.zeros((5, 5)); rho = np.zeros(5)
    for i in range(5):
        y = np.nanmean(M[i], 1)                                     # (δ, 5) 문장 평균 (프레임 z 단위)
        y_unit = (y - clip_mean_z[None, :]) / step_scale[None, :]   # 선택된 눈금(clip-σ 또는 frame-σ) 단위
        for j in range(5):
            R[i, j] = np.polyfit(dsa, y_unit[:, j], 1)[0]
        rho[i] = _spearman(dsa, y_unit[:, i])
    diag = np.diag(R)
    off = np.abs(R).sum(1) - np.abs(diag)
    ortho = np.abs(diag) / (np.abs(diag) + off + 1e-9)

    q = {}
    if not a.no_judge:
        if N is not None and a.judge_dev == a.dev:
            N.unload()
        from soma_flow.evaluation.judge import judge
        J = judge(waves, texts, dev=a.judge_dev, clarity=False)
        for (k, i, d), m, c in zip(keys, J["mos"], J["cer"]):
            q.setdefault((i, d), []).append((m, c))
    qm = {key: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))) for key, v in q.items()}
    base = qm.get((0, 0.0))

    vtl_z = np.nanmean(M[0], 1)[:, 0]
    vtl_cm = vtl_z * std_arr[0] + mean_arr[0]
    i0 = ds.index(0.0)
    vtl_detail = []
    for di, d in enumerate(ds):
        in_z = float(anc[0] + d * step_scale[0])
        in_cm = in_z * float(std_arr[0]) + float(mean_arr[0])
        vtl_detail.append(dict(delta=d, input_z=round(in_z, 4), input_cm=round(in_cm, 2),
                               z=round(float(vtl_z[di]), 4),
                               clip_z=round(float((vtl_z[di] - clip_mean_z[0]) / step_scale[0]), 4),
                               vtl_cm=round(float(vtl_cm[di]), 2),
                               diff_cm=round(float(vtl_cm[di] - vtl_cm[i0]), 2),
                               F1_hz=round(float(np.nanmean(FM[di, :, 0])), 1),
                               F2_hz=round(float(np.nanmean(FM[di, :, 1])), 1),
                               F3_hz=round(float(np.nanmean(FM[di, :, 2])), 1),
                               f0_med_hz=round(float(np.nanmean(F0M[0, di])), 1)))

    rep = dict(gen=a.gen, baseline=a.baseline, scale=a.scale, register_on=reg_on, deltas=ds,
               anchor=[round(float(x), 5) for x in anc],
               step_scale_z=[round(float(x), 5) for x in step_scale],
               names=NAMES, R=R.round(4).tolist(), pass_rule=PASS, channels=[], vtl_detail=vtl_detail,
               elapsed_s=round(time.time() - t0, 1))
    if (-1, None) in qm and base:
        rep["artic_off_vs_on"] = dict(mos_off=round(qm[(-1, None)][0], 3), cer_off=round(qm[(-1, None)][1], 4),
                                      mos_on=round(base[0], 3), cer_on=round(base[1], 4))
    for i in range(5):
        y_i = np.nanmean(M[i], 1)[:, i]
        y_i_unit = (y_i - clip_mean_z[i]) / step_scale[i]
        ch = dict(name=NAMES[i], diag=round(float(diag[i]), 4), rho=round(float(rho[i]), 3), ortho=round(float(ortho[i]), 3),
                  measured_z=[round(float(v), 3) for v in y_i],
                  measured=[round(float(v), 3) for v in y_i_unit],
                  f0_med_hz=[round(float(v), 1) for v in np.nanmean(F0M[i], 1)])
        ok = diag[i] >= PASS["diag"] and rho[i] >= PASS["rho"] and ortho[i] >= PASS["ortho"]
        if base:
            ext = [qm[(0 if d == 0.0 else i, d)] for d in ds if (0 if d == 0.0 else i, d) in qm]
            ch["mos_by_delta"] = [round(m, 3) for m, _ in ext]
            ch["cer_by_delta"] = [round(c, 4) for _, c in ext]
            ch["mos_min"] = round(min(m for m, _ in ext), 3); ch["cer_max"] = round(max(c for _, c in ext), 4)
            ok = ok and base[0] - ch["mos_min"] <= PASS["mos_down"] and ch["cer_max"] - base[1] <= PASS["cer_up"]
        ch["controllable"] = bool(ok)
        rep["channels"].append(ch)
    jpath = os.path.join(HERE, f"causal8{tag_suf}_report.json")
    mpath = os.path.join(HERE, f"causal8{tag_suf}_report.md")
    json.dump(rep, open(jpath, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    L = [f"# V8 발성 기관 인과 개입 시험 ({a.gen}, baseline={a.baseline}, scale={a.scale}, register_on={reg_on}, δ={ds})", "",
         "| 기관 | 제어력(대각) | 단조성 ρ | 직교성 | 최저 MOS | 최대 CER | 판정 |", "|---|---|---|---|---|---|---|"]
    for c in rep["channels"]:
        L.append(f"| {c['name']} | {c['diag']:+.3f} | {c['rho']:+.2f} | {c['ortho']:.2f} | {c.get('mos_min', '-')} | {c.get('cer_max', '-')} | "
                 f"{'제어 가능' if c['controllable'] else '미달'} |")
    L += ["", "## 성도 길이(vtl) 상세 실측 (3문장 평균)", "",
          "| δ | 입력 (cm) | 측정 (cm) | 기준 대비 | F1 (Hz) | F2 (Hz) | F3 (Hz) | F0 중앙값 (Hz) |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in vtl_detail:
        L.append(f"| {r['delta']:+.0f}σ | {r['input_cm']:.2f} | {r['vtl_cm']:.2f} | {r['diff_cm']:+.2f} | {r['F1_hz']:.0f} | {r['F2_hz']:.0f} | {r['F3_hz']:.0f} | {r['f0_med_hz']:.1f} |")
    L += ["", f"반응 행렬 R (행 = 개입, 열 = 측정, {a.scale}-σ/{a.scale}-σ)", "", "| | " + " | ".join(n.split('(')[0] for n in NAMES) + " |",
          "|---|" + "---|" * 5]
    for i in range(5):
        L.append(f"| {NAMES[i].split('(')[0]} | " + " | ".join(f"{R[i, j]:+.3f}" for j in range(5)) + " |")
    open(mpath, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
