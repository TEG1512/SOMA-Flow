"""모델 세대별 체크포인트 경로.

세대(gen) = "" (지금 쓰는 목소리: 말하는 법 20,000단계 고정본 위에 학습한 것) · "v3" (끝까지 학습한 말하는 법 모델 위에 다시 학습) …
  - 학습 스크립트는 환경변수 LUNA_GEN 으로 어느 세대를 만들지 정한다.
  - 합성(infer)은 LUNA_GEN 이 없으면 ckpt/active.json 의 세대를 쓴다(검증을 통과한 세대만 여기에 기록된다).
파일 이름: flow2_latest.pt → flow2_latest_v3.pt 처럼 세대 꼬리표를 붙인다. 세대 "" 는 예전 이름 그대로."""
import json
import os
from soma_flow.paths import CKPT_DIR, workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import os
import os

CK = CKPT_DIR
ACTIVE = os.path.join(CK, "active.json")


def gen():
    g = os.environ.get("LUNA_GEN")
    if g is not None:
        return g
    try:
        return json.load(open(ACTIVE, encoding="utf-8")).get("gen", "")
    except Exception:
        return ""


def p(name, g=None):
    g = gen() if g is None else g
    if not g:
        return os.path.join(CK, name)
    b, e = os.path.splitext(name)
    return os.path.join(CK, f"{b}_{g}{e}")


def base(g=None):
    g = gen() if g is None else g
    return os.path.join(CK, f"base_{g}.pt" if g else "base_for_flow.pt")


def vocft_data(g=None):
    """보코더 짝 데이터 폴더."""
    g = gen() if g is None else g
    if not g:
        return os.path.join(SOMA_DATA_ROOT, "vocft")
    return os.path.join(SOMA_DATA_ROOT, f"vocft_{g}")


def from_gen():
    """새 세대가 flow·리듬·보코더를 이어받을 이전 세대. LUNA_FROM_GEN 이 없으면 예전처럼 기본 세대("")."""
    return os.environ.get("LUNA_FROM_GEN", "")


def bank(g=None):
    g = gen() if g is None else g
    return os.path.join(workdir("speech"), "nonverbal" + (f"_{g}" if g else ""))
