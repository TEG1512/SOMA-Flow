"""V8 후속 자동 실행기 — 발성 기관 추출 마무리부터 인과 개입 시험까지 사람 손 없이.
  P1) 전수 검사·통계: train8 이 띄운 `artic stats`(검사 포함)가 끝나길 기다린다.
      verify.json 이 없거나 통계가 검사보다 오래됐으면 직접 `artic verify` → `artic stats --no-verify`.
  P2) 물리 엔진 보정: `artic_phys calibrate` (새 통계 기준으로 phys_calib.json · soma_artic.json · phys_check.json 다시)
  P3) 인과 개입 시험: 체인이 S7(판정)까지 끝나면 `soma_flow.evaluation.causal_intervention` (S7 전에 체인이 30분 넘게 꺼져 있고 S4 묶기가 끝났으면 그때도 실행)
진행 기록은 체인과 같은 chain_v8_train_state.json (P 단계 이름) → 꺼졌다 다시 켜도 끝난 단계는 건너뜀.
사용: python -m soma_flow.pipeline.post_v8   (로그: soma_v8/post_v8_run.log · 결과 요약: soma_v8/post_v8_report.json)"""
import json
import os
from soma_flow.paths import REPO_ROOT, workdir
import os
import sys
import time

HERE = workdir("v8")
VL = REPO_ROOT
sys.path.insert(0, VL)
from soma_flow.pipeline import chain_utils as C4
from soma_flow.articulatory import features as AR

C4.STATE = os.path.join(HERE, "chain_v8_train_state.json")
C4.GEN, C4.FROM = "v8", "v7"
REPORT = os.path.join(HERE, "post_v8_report.json")
VERIFY = os.path.join(AR.OUT, "verify.json")
P1, P2, P3 = "P1_발성기관_전수검사_v8", "P2_물리엔진보정_v8", "S8_인과개입_v8"


def rep(k, v):
    r = C4.jload(REPORT); r[k] = v
    json.dump(r, open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def free_commit_gb():
    import psutil
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    return (vm.available + sw.free) / 2 ** 30


def wait_memory(need=8.0):
    """가상 메모리(페이징) 여유가 부족하면 torch DLL 로딩이 실패한다(WinError 1455) → 여유 생길 때까지"""
    while free_commit_gb() < need:
        C4.log(f"메모리 여유 {free_commit_gb():.1f}GB < {need}GB — 1분 뒤 다시 확인")
        time.sleep(60)


def mtime(p):
    return os.path.getmtime(p) if os.path.exists(p) else 0.0


def p1():
    if P1 in C4.jload(C4.STATE):
        return
    while C4.running("soma_flow.articulatory.features"):                         # train8 이 띄운 stats(검사 포함)·추출이 끝날 때까지
        time.sleep(60)
    if not os.path.exists(AR.DONE):
        C4.log("!! extract_done 이 없습니다 — 추출이 끝나지 않았습니다. 10분 뒤 다시"); time.sleep(600); return p1()
    if mtime(VERIFY) < mtime(AR.DONE) or mtime(AR.STATS) < mtime(VERIFY):
        wait_memory()
        C4.run("P1a_전수검사_v8", ["soma_flow.articulatory.features", "verify", "--workers", "8"], gen="v8")
        C4.run("P1b_통계_v8", ["soma_flow.articulatory.features", "stats", "--no-verify"], gen="v8")
    v = C4.jload(VERIFY)
    rep("verify", v)
    C4.log(f"전수 검사 결과: {v}")
    C4.mark(P1, json.dumps(v, ensure_ascii=False))


def p2():
    if P2 in C4.jload(C4.STATE):
        return
    wait_memory()
    C4.run(P2, ["soma_flow.articulatory.physics_bridge", "calibrate"], gen="v8")
    rep("phys_calib", C4.jload(os.path.join(AR.OUT, "phys_calib.json")))
    rep("phys_check", C4.jload(os.path.join(AR.OUT, "phys_check.json")))


def p3():
    off = 0
    while True:
        s = C4.jload(C4.STATE)
        if P3 in s:
            return
        if "S7_v6b넘는지_판정" in s:
            break
        chain_on = C4.running("soma_flow.pipeline.run_v8") or C4.running("tts4.") or C4.running("tools.") or C4.running("soma_flow.training.train_speaker")
        off = 0 if chain_on else off + 1
        if off >= 6 and "S4_묶기_v8" in s:                     # 체인이 30분 넘게 멈췄지만 V8 모델은 묶여 있음 → 시험은 진행
            C4.log("체인이 멈춰 있지만 S4 묶기가 끝나 인과 개입 시험을 진행합니다"); break
        time.sleep(300)
    while C4.running("soma_flow.evaluation.causal_intervention"):                        # 다른 곳에서 이미 돌고 있으면 기다림
        time.sleep(60)
    if P3 in C4.jload(C4.STATE):
        return
    wait_memory()
    C4.run(P3, ["soma_flow.evaluation.causal_intervention", "--gen", "v8", "--dev", "cuda:0", "--judge-dev", "cuda:1"], gen="v8")
    rep("causal8", C4.jload(os.path.join(HERE, "causal8_report.json")))


def main():
    C4.log("V8 후속 자동 실행기 시작")
    p1(); p2(); p3()
    C4.log("V8 후속 완료: 전수 검사 · 물리 보정 · 인과 개입 시험 → soma_v8/post_v8_report.json")


if __name__ == "__main__":
    main()
