"""실행 위치 설정. 공개 저장소에는 데이터·가중치가 없으므로 모든 위치를 환경변수로 바꿀 수 있다.
  SOMA_DATA_ROOT : 전처리된 멜·F0·발성기관 지표 폴더          (기본 ./data)
  SOMA_EXT_ROOT  : 외부 도구(RMVPE, 보컬 분리기, HuBERT 등)     (기본 ./external)
  SOMA_CKPT_DIR  : 학습 체크포인트 (비공개 가중치)               (기본 ./checkpoints)
  SOMA_RUNS_DIR  : 로그·평가 결과·커버 출력                      (기본 ./runs)"""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOMA_DATA_ROOT = os.environ.get("SOMA_DATA_ROOT", os.path.join(REPO_ROOT, "data"))
SOMA_EXT_ROOT = os.environ.get("SOMA_EXT_ROOT", os.path.join(REPO_ROOT, "external"))
CKPT_DIR = os.environ.get("SOMA_CKPT_DIR", os.path.join(REPO_ROOT, "checkpoints"))
SING_CKPT_DIR = os.path.join(CKPT_DIR, "singing")
RUNS_DIR = os.environ.get("SOMA_RUNS_DIR", os.path.join(REPO_ROOT, "runs"))
COVERS_DIR = os.path.join(RUNS_DIR, "covers")


def workdir(name):
    """단계별 작업 폴더(로그·중간 결과). 없으면 만든다."""
    d = os.path.join(RUNS_DIR, name)
    os.makedirs(d, exist_ok=True)
    return d
