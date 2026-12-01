"""V8 발성 기관 입구 인과 개입 시험 — "기관 상수 하나를 바꾸면 소리가 정말 그 방향으로만 움직이는가".

설계
  · 몸 벡터는 소마로 고정, 기관 상수 = 소마 앵커 + δ·e_i  (i = 성도 길이·H1−H2·기울기·숨 섞임·비강, δ ∈ {−2,−1,0,+1,+2} σ)
  · 같은 문장·같은 시드로 합성 → 학습 데이터와 똑같은 추정기(artic.from_audio)로 다시 잰다
  · 지표
      반응 행렬 R[i,j] = 개입 i 에 대한 측정 j 의 기울기(z/z)       대각 = 제어력(1 이면 완벽 추종)
      단조성      = 대각 채널이 δ 순서대로 움직인 비율(스피어만 ρ)
      직교성      = |대각| / (|대각| + 비대각 |R| 합)               1 에 가까울수록 다른 기관을 건드리지 않음
      무력화 대조  = 기관 입력을 끈 합성(body=soma) 대비 기준점(δ=0) 차이
      품질 유지    = UTMOS·CER (soma_flow.evaluation.judge.judge) 의 δ=0 대비 변화
  · 판정: 대각 ≥ 0.3 · ρ ≥ 0.9 · 직교성 ≥ 0.5 · CER 증가 ≤ 3%p · MOS 하락 ≤ 0.3 인 채널을 '제어 가능'으로
사용: python -m soma_flow.evaluation.causal_intervention [--gen v8] [--dev cuda:0] [--judge-dev cuda:1] [--deltas -2,-1,0,1,2]
결과: soma_v8/causal8_report.json · causal8_report.md · samples/causal8/*.wav"""
import argparse
import os
from soma_flow.paths import REPO_ROOT, workdir
import json
import os
import sys
import time

import numpy as np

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
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--judge-dev", default="cuda:1")
    ap.add_argument("--deltas", default="-2,-1,0,1,2")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-judge", action="store_true")
    a = ap.parse_args()
    ds = [float(x) for x in a.deltas.split(",")]
    if 0.0 not in ds:
        ds = sorted(ds + [0.0])
    from soma_flow.synthesis.voice_service import Neural
    from soma_flow.articulatory.physics_bridge import soma_anchor
    N = Neural()
    N.load(a.dev, a.gen)
    if not hasattr(N.v.M, "artic"):
        raise SystemExit(f"세대 {a.gen!r} 모델에 발성 기관 입구(artic)가 없습니다 — V8 체크포인트인지 확인해 주세요")
    anc = soma_anchor()
    anc = np.zeros(5, np.float32) if anc is None else anc
    sd = os.path.join(HERE, "samples", "causal8"); os.makedirs(sd, exist_ok=True)
    import soundfile as sf

    def synth(body, text):
        import torch
        torch.manual_seed(a.seed)
        w, _f0, _info = N.render(dict(text=text, body=body, seed=a.seed, split=False))
        return w

    st = AR._stats()

    def meas(w):
        z = AR.from_audio(w)
        c = AR.clip_const(z).astype(np.float32)
        # H1−H2: 고음 가드가 무효(원값 0)로 둔 프레임은 norm() 이 −mean/std 로 바꿔 넣는다 → 빼고 중앙값
        raw4 = z[:, 4] * st["std"][4] + st["mean"][4]
        v = (z[:, 9] > .5) & (z[:, 0] != 0) & (np.abs(raw4) > 1e-3)
        c[AR.CLIP.index(4)] = float(np.median(z[v, 4])) if v.sum() >= 5 else np.nan
        return c

    t0 = time.time()
    waves, texts, keys = [], [], []
    M = np.zeros((5, len(ds), len(TEXTS), 5), np.float32)        # 개입 i, δ, 문장, 측정 j
    for k, text in enumerate(TEXTS):
        for i in range(5):
            for di, d in enumerate(ds):
                if d == 0 and i > 0:
                    M[i, di, k] = M[0, ds.index(0.0), k]; continue
                delta = [0.0] * 5; delta[i] = d
                w = synth(dict(mode="artic", const=(anc + np.array(delta, np.float32)).tolist()), text)
                M[i, di, k] = meas(w)
                tag = f"t{k}_c{i}_d{d:+.0f}"
                sf.write(os.path.join(sd, tag + ".wav"), w, 44100)
                waves.append(w); texts.append(text); keys.append((k, i, d))
        w = synth(dict(mode="soma"), text)                           # 기관 입력 끔 대조
        sf.write(os.path.join(sd, f"t{k}_off.wav"), w, 44100)
        waves.append(w); texts.append(text); keys.append((k, -1, None))
        print(f"  문장 {k + 1}/{len(TEXTS)} 합성·측정 끝 ({time.time() - t0:.0f}s)", flush=True)

    dsa = np.array(ds)
    R = np.zeros((5, 5)); rho = np.zeros(5)
    for i in range(5):
        y = np.nanmean(M[i], 1)                                     # (δ, 5) 문장 평균 (H1−H2 무측정은 제외)
        for j in range(5):
            R[i, j] = np.polyfit(dsa, y[:, j], 1)[0]
        rho[i] = _spearman(dsa, y[:, i])
    diag = np.diag(R)
    off = np.abs(R).sum(1) - np.abs(diag)
    ortho = np.abs(diag) / (np.abs(diag) + off + 1e-9)

    q = {}
    if not a.no_judge:
        from soma_flow.evaluation.judge import judge
        J = judge(waves, texts, dev=a.judge_dev, clarity=False)
        for (k, i, d), m, c in zip(keys, J["mos"], J["cer"]):
            q.setdefault((i, d), []).append((m, c))
    qm = {key: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))) for key, v in q.items()}
    base = qm.get((0, 0.0))

    rep = dict(gen=a.gen, deltas=ds, anchor=anc.tolist(), names=NAMES, R=R.round(4).tolist(), pass_rule=PASS, channels=[],
               elapsed_s=round(time.time() - t0, 1))
    if (-1, None) in qm and base:
        rep["artic_off_vs_on"] = dict(mos_off=round(qm[(-1, None)][0], 3), cer_off=round(qm[(-1, None)][1], 4),
                                      mos_on=round(base[0], 3), cer_on=round(base[1], 4))
    for i in range(5):
        ch = dict(name=NAMES[i], diag=round(float(diag[i]), 4), rho=round(float(rho[i]), 3), ortho=round(float(ortho[i]), 3),
                  measured=[round(float(v), 3) for v in np.nanmean(M[i], 1)[:, i]])
        ok = diag[i] >= PASS["diag"] and rho[i] >= PASS["rho"] and ortho[i] >= PASS["ortho"]
        if base:
            ext = [qm[(i, d)] for d in ds if (i, d) in qm]
            ch["mos_min"] = round(min(m for m, _ in ext), 3); ch["cer_max"] = round(max(c for _, c in ext), 4)
            ok = ok and base[0] - ch["mos_min"] <= PASS["mos_down"] and ch["cer_max"] - base[1] <= PASS["cer_up"]
        ch["controllable"] = bool(ok)
        rep["channels"].append(ch)
    json.dump(rep, open(os.path.join(HERE, "causal8_report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    L = [f"# V8 발성 기관 인과 개입 시험 ({a.gen}, δ={ds})", "",
         "| 기관 | 제어력(대각) | 단조성 ρ | 직교성 | 최저 MOS | 최대 CER | 판정 |", "|---|---|---|---|---|---|---|"]
    for c in rep["channels"]:
        L.append(f"| {c['name']} | {c['diag']:+.3f} | {c['rho']:+.2f} | {c['ortho']:.2f} | {c.get('mos_min', '-')} | {c.get('cer_max', '-')} | "
                 f"{'제어 가능' if c['controllable'] else '미달'} |")
    L += ["", "반응 행렬 R (행 = 개입, 열 = 측정, z/z)", "", "| | " + " | ".join(n.split('(')[0] for n in NAMES) + " |",
          "|---|" + "---|" * 5]
    for i in range(5):
        L.append(f"| {NAMES[i].split('(')[0]} | " + " | ".join(f"{R[i, j]:+.3f}" for j in range(5)) + " |")
    open(os.path.join(HERE, "causal8_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
