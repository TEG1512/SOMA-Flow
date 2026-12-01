"""소마 목소리 v4: 구어(KsponSpeech) 발음 추가 학습 파이프라인. v3 재학습이 끝나면 자동으로 시작한다.
꺼져도 다시 실행하면 끝난 단계는 건너뛰고, 학습 중이던 단계는 이어서 한다.

  0) 기다리기: v3 파이프라인(retrain_chain)의 8단계(비교)가 끝날 때까지. 도중에 v3 가 꺼지면 다시 띄운다(최대 3번).
  1) KsponSpeech 전처리 (구어 발화 약 7만 개 → $SOMA_DATA_ROOT/kspon_mel)
  2) 말하는 법 모델 구어 추가 학습 30,000단계 (base_v3 → base_v4, 8kHz 아래만)
  3) flow 디코더 v4 20,000단계 (v3 에서 이어서)        4) 리듬 v4 10,000단계 (v3 에서)
  5) 보코더 짝 데이터 v4 (D 드라이브)                  6) 보코더 v4 10,000단계 (v3 에서)
  7) 웃음·숨 모음집 v4
  8) 그 시점 소마 목소리 세대와 비교 — 발음 오류가 줄고 사람다움이 유지될 때만 교체
  9) '그니까·잠깐만·오늘은' 발음 측정(새 세대 / 비교 대상)
사용: python -m soma_flow.pipeline.chain_utils"""
import json
import os
from soma_flow.paths import REPO_ROOT, CKPT_DIR, workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import os
import subprocess
import sys
import time

import psutil
import os

HERE = workdir("speech")
ROOT = REPO_ROOT
CK = CKPT_DIR
STATE = os.path.join(HERE, "chain_v4_state.json")
V3_STATE = os.path.join(HERE, "chain_state.json")
V3_BAT = os.path.join(os.path.dirname(ROOT), "RetrainVoiceV3.bat")
GEN, FROM = "v4", "v3"
PY = sys.executable


def log(*a):
    print(time.strftime("[%m-%d %H:%M]"), *a, flush=True)


def jload(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return {}


import threading as _th
_MARK_LOCK = _th.Lock()


def mark(k, v=None):
    with _MARK_LOCK:                                           # par() 로 여러 단계가 동시에 끝나도 서로 덮어쓰지 않게
        s = jload(STATE); s[k] = v or time.strftime("%Y-%m-%d %H:%M")
        tmp = STATE + ".tmp"
        json.dump(s, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        os.replace(tmp, STATE)


def par(*steps):
    """서로 결과를 기다릴 필요 없는 단계를 동시에(두 GPU, 또는 한 GPU 를 나눠). steps: (이름, 인자[, run 의 키워드 dict]).
    하나라도 3번 실패하면 나머지가 끝난 뒤 체인을 멈춘다(끝난 단계는 기록돼 있어 다시 실행하면 이어서)."""
    bad = []

    def one(st):
        try:
            run(st[0], st[1], **(st[2] if len(st) > 2 else {}))
        except SystemExit:
            bad.append(st[0])

    ts = [_th.Thread(target=one, args=(st,), daemon=True) for st in steps]
    log("동시 실행: " + " · ".join(st[0] for st in steps))
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if bad:
        log(f"!! 동시 실행 중 실패: {bad}"); sys.exit(1)


def running(mod):
    for p in psutil.process_iter(["cmdline"]):
        try:
            c = " ".join(p.info["cmdline"] or [])
        except Exception:
            continue
        if f"-m {mod}" in c and "python" in c.lower():
            return True
    return False


def wait_v3():
    if "0_v3대기" in jload(STATE):
        return
    log("v3 재학습이 끝나기를 기다립니다 (5분마다 확인)")
    relaunch, missing = 0, 0
    while "8_비교" not in jload(V3_STATE):
        if running("(이전 버전 모듈 retrain_chain)"):
            missing = 0
        else:
            missing += 1
            if missing >= 2:                                  # 10분 넘게 v3 가 안 돌고 있으면 다시 띄운다(GPU 재설정 등)
                if relaunch >= 3:
                    log("v3 가 3번 다시 띄워도 끝나지 않았습니다. 멈춥니다."); sys.exit(2)
                relaunch += 1; missing = 0
                log(f"v3 파이프라인이 꺼져 있어 다시 시작합니다 ({relaunch}/3)")
                subprocess.Popen(["cmd", "/c", "start", "", V3_BAT], cwd=os.path.dirname(V3_BAT))
        time.sleep(300)
    while running("(이전 버전 모듈 retrain_chain)"):                       # 마지막 정리가 끝나 프로세스가 내려갈 때까지
        time.sleep(30)
    mark("0_v3대기"); log("v3 완료 확인 → v4 시작")


def run(name, args, gen=GEN, env_extra=None):
    if name in jload(STATE):
        log(f"{name}: 이미 끝남, 건너뜀"); return
    log(f"== {name} 시작")
    env = dict(os.environ, LUNA_GEN=gen, LUNA_FROM_GEN=FROM, PYTORCH_ALLOC_CONF="expandable_segments:True",
               PYTHONIOENCODING="utf-8", **(env_extra or {}))
    for attempt in range(3):                                   # 하드웨어 재설정 등으로 꺼지면 같은 단계를 이어서 다시
        r = subprocess.run([PY, "-m"] + args, cwd=ROOT, env=env)
        if r.returncode == 0:
            mark(name); return
        log(f"!! {name} 실패(코드 {r.returncode}), {attempt + 1}/3 — 1분 뒤 이어서 다시 시도")
        time.sleep(60)
    log(f"!! {name} 3번 실패. 이 창을 닫고 WaitThenV4.bat 을 다시 실행하면 이 단계부터 이어서 합니다.")
    sys.exit(1)


def cleanup(name, manifest, min_rows, paths):
    """전처리 결과가 충분히 만들어졌을 때만 원본을 지운다(사용자 요청: 전처리 뒤 안 쓰는 원본 삭제)."""
    import shutil
    if name in jload(STATE):
        return
    n = sum(1 for _ in open(manifest, encoding="utf-8")) if os.path.exists(manifest) else 0
    if n < min_rows:
        log(f"{name}: 전처리 결과가 {n}개뿐이라(기준 {min_rows}) 원본을 지우지 않습니다"); return
    for p in paths:
        if os.path.exists(p):
            shutil.rmtree(p, ignore_errors=True)
            log(f"{name}: 지움 → {p}")
    mark(name)



# 이전 세대 학습 체인 실행부는 공개본에서 제외했습니다. 이 파일은 run/log/mark 등 공용 함수만 제공합니다.
