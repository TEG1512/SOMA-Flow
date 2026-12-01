"""SOMA Flow V8 학습·평가 체인. 전처리된 데이터(docs/data_card.md 형식)가 준비된 상태에서 실행한다. 꺼져도 이어서.
  S0b) 발성기관 지표 추출 → artic_v8/*.npy + stats.json
  S1) 말하는 법 V8 (Speaker8: 300k · 발성기관 입구 · 음표 입구 · 몸 CFG) → base_v8.pt
  S2) 통합 flow V8 (90k · 말 + 노래 커버 40% + SVS 20%) → flow2_latest_v8.pt
  S3) flow·보코더 이어 학습 V8 (20k) → flow2_joint_v8.pt · bigvgan_ft_v8.pt
  S4) safetensors 묶기 → soma_flow_v8.safetensors
  S5~S8) 벤치마크 · SVS 시험곡 · 이전 세대 대비 판정 · 인과 개입 시험
사용: python -m soma_flow.pipeline.run_v8"""
import os
import os
from soma_flow.paths import REPO_ROOT, RUNS_DIR, workdir

from soma_flow.pipeline import chain_utils as C4

HERE = workdir("v8")
VL = REPO_ROOT
C4.STATE = os.path.join(HERE, "chain_v8_train_state.json")
C4.GEN, C4.FROM = "v8", "v7"
ENV = dict(LUNA_BASE_SPK=os.path.join(C4.CK, "base_v8.pt"), LUNA_FLOW_SVS_P="0.2", LUNA_FLOW_SING_P="0.4",
           LUNA_SING_CFG_DROP="0", LUNA_SING_GRL_W="0", LUNA_SING_BODYMOD="0", LUNA_SING_SEP_GEMB="1", LUNA_FLOW_BODY_FROM="v6b",
           LUNA_SING_ARTIC="1")       # 노래 커버 입구에도 발성 기관 상수(0 시작 → 처음엔 v6b 그대로)


def main():
    # 데이터는 docs/data_card.md 형식에 맞춰 사전에 준비되어 있다고 가정한다.
    C4.run("S0b_발성기관추출", ["soma_flow.articulatory.features", "extract", "--workers", "14"], gen="v8")
    C4.run("S1_말하는법_v8", ["soma_flow.training.train_speaker", "--dev", "cuda:0", "--eval-dev", "cuda:1", "--steps", "300000"], gen="v8")
    C4.run("S2_통합flow_v8", ["soma_flow.training.train_flow", "--dev", "cuda:0", "--eval-dev", "cuda:1", "--steps", "90000"], gen="v8", env_extra=ENV)
    C4.run("S3_이어학습_v8", ["soma_flow.training.train_joint_vocoder", "--dev", "cuda:0", "--eval-dev", "cuda:1", "--steps", "20000"], gen="v8", env_extra=ENV)
    C4.run("S4_묶기_v8", ["soma_flow.export.pack_safetensors", "--gen", "v8", "--check"], gen="v8")
    C4.run("S5_벤치마크_v8", ["soma_flow.evaluation.benchmark", "--gens", "v6b", "v7", "v8", "--dev", "cuda:0", "--out", os.path.join(RUNS_DIR, "bench", "v8_release")], gen="v8")
    C4.run("S6_SVS시험", ["soma_flow.synthesis.svs", "동 해 물 과 백 두 산 이", "--notes", "67,67,69,71,72,71,69,67", "--beats", "1,1,1,1,1,1,1,2",
                        "--bpm", "90", "--out", os.path.join(RUNS_DIR, "bench", "v8_release", "svs_test.wav")], gen="v8")
    C4.run("S7_v6b넘는지_판정", ["soma_flow.evaluation.acceptance"], gen="v8")
    C4.run("S8_인과개입_v8", ["soma_flow.evaluation.causal_intervention", "--gen", "v8", "--dev", "cuda:0", "--judge-dev", "cuda:1"], gen="v8")   # post_v8 가 먼저 하면 건너뜀
    C4.log("V8 완료: base_v8.pt · flow2_joint_v8.pt · bigvgan_ft_v8.pt · soma_flow_v8.safetensors")


if __name__ == "__main__":
    main()



