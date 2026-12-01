"""V8 S7: v6b 를 넘었는지 판정. 노래(같은 곡 커버 A/B) + 말하기(bench_soma 결과). 기록: bench/v8_release/accept.json
통과 조건: 노래 — 원곡 쪽 뒤집힘 구간 ≤ v6b, 가사 CER ≤ v6b+0.02, 소마 닮음 ≥ v6b-0.02 · 말하기 — CER ≤ v6b, MOS ≥ v6b.
active.json 은 바꾸지 않는다(저자 청취 뒤 결정)."""
import json, os, subprocess, sys
import os
from soma_flow.paths import REPO_ROOT, RUNS_DIR, COVERS_DIR
VL = REPO_ROOT
OUT = os.path.join(RUNS_DIR, "bench", "v8_release")
SONG = os.path.join(COVERS_DIR, "_ab", "ab_v6b", "source")


def main():
    src = next((os.path.join(os.path.dirname(SONG), f) for f in os.listdir(os.path.dirname(SONG)) if f.startswith("source.")), None)
    d6, d8 = os.path.join(COVERS_DIR, "_ab", "ab_v6b"), os.path.join(OUT, "ab_v8")
    if not os.path.exists(os.path.join(d8, "soma_vocal.wav")):
        subprocess.run([sys.executable, "-u", "-m", "soma_flow.synthesis.cover", src, "--ckpt", "gen:v8", "--dev", "cuda:0", "--takes", "1",
                        "--fit", "none", "--body-cfg", "1", "--cute", "1", "--body-mix", "", "--out", d8], cwd=VL, check=True)
    for d in (d6, d8):
        if not os.path.exists(os.path.join(d, "flip_check.json")):
            subprocess.run([sys.executable, "-m", "soma_flow.evaluation.cover_flip", d, "--dev", "cuda:0"], cwd=VL, check=True)
    subprocess.run([sys.executable, "-m", "soma_flow.evaluation.cover_ab", d6, d8, "--dev", "cuda:0", "--lang", "ja"], cwd=VL, check=True)
    ab = json.load(open(os.path.join(os.path.dirname(d6), "ab_result.json"), encoding="utf-8"))
    a, b = ab["ab_v6b"], ab["ab_v8"]
    sing_ok = b["flips"] <= a["flips"] and b["lyric_cer"] <= a["lyric_cer"] + .02 and b["sim_soma"] >= a["sim_soma"] - .02
    sp = json.load(open(os.path.join(OUT, "result.json"), encoding="utf-8"))["speech"]
    best = [g for g in ("v6b", "v7") if g in sp]
    speech_ok = all(sp["v8"]["cer"] <= sp[g]["cer"] and sp["v8"]["mos"] >= sp[g]["mos"] for g in best)   # 말하기: v6b · v7 둘 다 넘어야
    rec = dict(sing=dict(v6b=a, v8=b, ok=sing_ok), speech=dict(**{g: sp[g] for g in best}, v8=sp["v8"], ok=speech_ok), pass_all=sing_ok and speech_ok)
    json.dump(rec, open(os.path.join(OUT, "accept.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print("판정:", "통과" if rec["pass_all"] else "미달", "· 노래", sing_ok, "· 말하기", speech_ok, flush=True)


if __name__ == "__main__":
    main()
