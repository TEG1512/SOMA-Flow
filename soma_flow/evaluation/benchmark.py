"""SOMA Flow 벤치마크 (V8 계획 0-2). 세대마다 별도 프로세스로 같은 문장을 합성해 같은 기준으로 잰다.
  말하기: CER(Whisper) · UTMOS · 소마 음색 닮음(ECAPA) · 말투(애니체↔대화체) 닮음 · 운율 분산(같은 문장 5회) · 짧은 문장 실패 · 속도
  노래: soma_flow.synthesis.cover(테이크 1, 빠른 설정)로 곡 몇 개 → 가사 CER · 구간 뒤집힘(cover_flip) · 커버끼리 닮음
  A/B: 세대 쌍 무작위 청취 묶음(bench/listen/…)
사용: python tools/bench_soma.py [--gens v6 v6b v7] [--songs EKEts5IShas SzszEDwLL2c] [--dev cuda:1]
결과: voicelab/bench/<날짜>/result.json + report.md"""
import argparse
import os
from soma_flow.paths import REPO_ROOT, RUNS_DIR, COVERS_DIR, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import os

VL = REPO_ROOT
sys.path.insert(0, VL)
PY = sys.executable
LINES = [("안녕하세요, 저는 소마예요.", "neutral"), ("헐, 방금 그거 봤어? 나 완전 놀랐잖아!", "surprised"),
         ("아니 근데 이건 좀 아니지 않아?", "neutral"), ("와, 채팅 고마워! 다들 밥은 먹었어?", "happy"),
         ("그건 너무 슬픈 이야기야.", "sad"), ("음, 그러니까 내 말은 그게 아니라.", "neutral"),
         ("오늘은 2026년 11월 27일이고, 방송은 저녁 8시에 시작해요.", "neutral"), ("응!", "happy"), ("헐", "surprised"),
         ("유튜브랑 치지직에서 동시에 방송해요. OK?", "neutral")]


def worker(gen, dev, out):
    """한 세대 합성(별도 프로세스: LUNA_GEN 이 모듈을 불러올 때 정해지므로)"""
    import soundfile as sf
    import torch
    from soma_flow.synthesis.infer import Voice
    v = Voice(dev)
    os.makedirs(out, exist_ok=True)
    meta = []
    for i, (t, e) in enumerate(LINES):
        for st in ("anime", "talk"):
            for s in range(5 if st == "anime" else 1):
                torch.manual_seed(100 * i + s)
                t0 = time.time()
                y = v.synth(t, emotion=e, style=st)
                y = np.asarray(y[0] if isinstance(y, tuple) else y, np.float32)
                p = os.path.join(out, f"{i:02d}_{st}_{s}.wav"); sf.write(p, y, 44100)
                meta.append(dict(i=i, style=st, seed=s, path=p, text=t, sec=len(y) / 44100, rt=round((time.time() - t0) / max(1e-3, len(y) / 44100), 3)))
    json.dump(meta, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def measure(gdirs, dev):
    import torch
    import torchaudio
    import soundfile as sf
    from soma_flow.evaluation.judge import judge
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    ec = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": dev},
                                        savedir=os.path.join(SOMA_DATA_ROOT, r"v6_mel\stream\_ecapa"), local_strategy=LocalStrategy.COPY)

    def emb(w):
        w16 = torchaudio.functional.resample(torch.from_numpy(w), 44100, 16000)
        with torch.inference_mode():
            e = ec.encode_batch(w16[None].to(dev)).squeeze()
        return torch.nn.functional.normalize(e.float(), dim=0).cpu().numpy()

    res = {}
    for g, d in gdirs.items():
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        W = {m["path"]: sf.read(m["path"], dtype="float32")[0] for m in meta}
        first = [m for m in meta if m["seed"] == 0]
        r = judge([W[m["path"]] for m in first], [m["text"] for m in first], dev)
        E = {p: emb(w) for p, w in W.items() if len(w) > 8000}
        an = [E[m["path"]] for m in first if m["style"] == "anime" and m["path"] in E]
        tk = [E[m["path"]] for m in first if m["style"] == "talk" and m["path"] in E]
        c = lambda xs: (lambda v: v / np.linalg.norm(v))(np.mean(xs, 0))
        style_sim = float(c(an) @ c(tk)) if an and tk else None
        # 운율 분산: 같은 문장 5회 길이·음높이 변동
        import pyworld as pw
        var = []
        for i in range(len(LINES)):
            ms = [m for m in meta if m["i"] == i and m["style"] == "anime"]
            durs = [m["sec"] for m in ms]
            f0s = []
            for m in ms:
                x = W[m["path"]].astype(np.float64)
                f, _ = pw.dio(x, 44100, frame_period=10); f = f[f > 50]
                if len(f):
                    f0s.append(np.median(f))
            if len(durs) > 1:
                var.append((float(np.std(durs) / np.mean(durs)), float(np.std(12 * np.log2(np.array(f0s) / np.mean(f0s)))) if len(f0s) > 1 else 0.))
        short = [m for m in first if LINES[m["i"]][0] in ("응!", "헐")]
        sh_cer = [r["cer"][first.index(m)] for m in short]
        res[g] = dict(cer=round(float(np.mean(r["cer"])), 4), mos=round(float(np.mean(r["mos"])), 3),
                      style_sim=round(style_sim, 3) if style_sim else None,
                      dur_cv=round(float(np.mean([v[0] for v in var])), 4), pitch_sd_st=round(float(np.mean([v[1] for v in var])), 3),
                      short_fail=sum(1 for x in sh_cer if x > .5), rt=round(float(np.median([m["rt"] for m in meta])), 3),
                      heard=r["heard"])
        print(g, {k: v for k, v in res[g].items() if k != "heard"}, flush=True)
    return res


def songs(gens_ck, ids, dev, out):
    rows = {}
    for vid in ids:
        src = None
        dd = os.path.join(COVERS_DIR, "_downloads", vid)
        for f in os.listdir(dd) if os.path.isdir(dd) else []:
            if f.startswith("song.") and f.rsplit(".", 1)[-1].lower() in ("wav", "flac", "mp3", "m4a", "webm", "opus"):
                src = os.path.join(dd, f)
        if not src:
            continue
        for name, ck in gens_ck.items():
            od = os.path.join(out, "covers", f"{vid}_{name}")
            if not os.path.exists(os.path.join(od, "soma_vocal.wav")):
                subprocess.run([PY, "-u", "-m", "soma_flow.synthesis.cover", src, "--ckpt", ck, "--dev", dev, "--takes", "1", "--fit", "none",
                                "--out", od], cwd=VL, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            if os.path.exists(os.path.join(od, "soma_vocal.wav")):
                r = subprocess.run([PY, "-m", "soma_flow.evaluation.cover_flip", od, "--dev", dev], cwd=VL, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace")
                try:
                    fj = json.load(open(os.path.join(od, "flip_check.json"), encoding="utf-8"))
                    v = list(fj.values())[0]
                    rows[f"{vid}_{name}"] = dict(flips=v["flips"], windows=v["windows"], mean_orig=v["mean_orig"], mean_soma=v["mean_soma"])
                except Exception:
                    rows[f"{vid}_{name}"] = dict(err=r.stderr[-300:])
    return rows


def listen(gdirs, out):
    """A/B 묶음: 같은 문장 세대 쌍, 이름 숨김 + 정답표"""
    ld = os.path.join(out, "listen"); os.makedirs(ld, exist_ok=True)
    gs = list(gdirs); key = []
    rnd = random.Random(0)
    for i in range(len(LINES)):
        for a in range(len(gs)):
            for b in range(a + 1, len(gs)):
                pair = [gs[a], gs[b]]; rnd.shuffle(pair)
                for k, g in zip("AB", pair):
                    shutil.copy(os.path.join(gdirs[g], f"{i:02d}_anime_0.wav"), os.path.join(ld, f"q{len(key):03d}_{k}.wav"))
                key.append(dict(q=len(key), text=LINES[i][0], A=pair[0], B=pair[1]))
    json.dump(key, open(os.path.join(out, "listen_key.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", nargs="+", default=["v6", "v6b", "v7"])
    ap.add_argument("--songs", nargs="*", default=["EKEts5IShas", "SzszEDwLL2c", "gq0C6-Qu1eQ"])
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--worker", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker, a.dev, a.out)
    out = a.out or os.path.join(RUNS_DIR, "bench", time.strftime("%Y%m%d_%H%M"))
    os.makedirs(out, exist_ok=True)
    gdirs = {}
    for g in a.gens:
        d = os.path.join(out, "speech", g)
        if not os.path.exists(os.path.join(d, "meta.json")):
            subprocess.run([PY, "-u", os.path.abspath(__file__), "--worker", g, "--dev", a.dev, "--out", d], cwd=VL,
                           env=dict(os.environ, LUNA_GEN=g, PYTHONIOENCODING="utf-8"))
        if os.path.exists(os.path.join(d, "meta.json")):
            gdirs[g] = d
    res = dict(speech=measure(gdirs, a.dev))
    listen(gdirs, out)
    ck = {"v6c": "singvc_v6c_latest.pt"}
    for g in a.gens:
        if g in ("v6b", "v7", "v8"):
            ck[g] = "gen:" + g
    res["sing"] = songs(ck, a.songs, a.dev, out)
    json.dump(res, open(os.path.join(out, "result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("# SOMA Flow 벤치마크\n\n## 말하기\n| 세대 | CER | MOS | 말투 간 닮음 | 길이 변동 | 음높이 변동(반음) | 짧은 문장 실패 | 실시간 배수 |\n|---|---|---|---|---|---|---|---|\n")
        for g, r in res["speech"].items():
            f.write(f"| {g} | {r['cer']} | {r['mos']} | {r['style_sim']} | {r['dur_cv']} | {r['pitch_sd_st']} | {r['short_fail']} | {r['rt']} |\n")
        f.write("\n## 노래 커버 (구간 뒤집힘 = 원곡 음색이 소마보다 가까운 2초 구간)\n| 곡_모델 | 뒤집힘/구간 | 원곡 닮음 | 소마 닮음 |\n|---|---|---|---|\n")
        for k, r in res["sing"].items():
            f.write(f"| {k} | {r.get('flips')}/{r.get('windows')} | {r.get('mean_orig')} | {r.get('mean_soma')} |\n")
        f.write("\n청취 묶음: listen/ (정답표 listen_key.json)\n")
    print("끝:", out, flush=True)


if __name__ == "__main__":
    main()
