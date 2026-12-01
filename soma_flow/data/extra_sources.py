"""flow·리듬 학습에 섞을 추가 데이터 묶음. 환경변수 LUNA_EXTRA="kspon,v5" (LUNA_FLOW_KSPON=1 은 "kspon" 과 같음).
원천(=녹음 대역)마다 묶음을 따로 만든다 → 한 배치 안의 대역이 같다. 반환 [(이름, 문장들, 대역 K)]"""
import json
import os
from soma_flow.paths import SOMA_DATA_ROOT, SOMA_EXT_ROOT
import os

import numpy as np
import os


def names():
    n = {x for x in os.environ.get("LUNA_EXTRA", "").split(",") if x}
    if os.environ.get("LUNA_FLOW_KSPON"):
        n.add("kspon")
    return n


def extra_groups(body):
    from soma_flow.text.korean import to_ids
    out = []
    want = names()
    if "kspon" in want:
        from soma_flow.data.audio_spec import COLLOQ_DIR as KS, HI_BIN
        from soma_flow.training.legacy_train_kspon import kspon_rows
        bp = os.path.join(KS, "body_vectors.json")
        if os.path.exists(bp):
            body.update({k: np.array(v, np.float32) for k, v in json.load(open(bp)).items()})
            out.append(("kspon", [r for r in kspon_rows() if r["spk"] in body], HI_BIN))
    if "v5" in want:
        from soma_flow.data.audio_spec import MULTI_DIR as V5
        mp, bp = os.path.join(V5, "manifest.jsonl"), os.path.join(V5, "body_vectors.json")
        if os.path.exists(mp) and os.path.exists(bp):
            body.update({k: np.array(v, np.float32) for k, v in json.load(open(bp)).items()})
            by = {}
            for l in open(mp, encoding="utf-8"):
                r = json.loads(l)
                if r["spk"] not in body:
                    continue
                try:
                    r["ids"], r["pos"] = to_ids(r["text"])
                except Exception:
                    continue
                if len(r["ids"]) + 2 < r["nf"] < 1100 and r["nf"] / len(r["ids"]) < 25:
                    by.setdefault((r["src"], int(r["band"])), []).append(r)
            for (src, K), rows in sorted(by.items()):
                if len(rows) >= int(os.environ.get("LUNA_V5_MIN", "50")):
                    out.append((src, rows, K))
    # v6a/v6b: 소마 몸 근처 증강(aug), 낮은 쪽 증강(auglo), 방송 정제(stream). 모두 사람 녹음 · 전 대역
    from soma_flow.models.acoustic import NMEL
    for name, d, rep_env, rep_def in (("aug", os.path.join(SOMA_DATA_ROOT, r"v6_mel\aug"), "LUNA_AUG_REPEAT", "2"),
                                      ("auglo", os.path.join(SOMA_DATA_ROOT, r"v6_mel\aug_low"), "LUNA_AUGLO_REPEAT", "1"),
                                      ("stream", os.path.join(SOMA_DATA_ROOT, r"v6_mel\stream"), "LUNA_STREAM_REPEAT", "2"),
                                      ("soma_self", os.path.join(SOMA_DATA_ROOT, r"v6_mel\soma_self"), "LUNA_SOMA_SELF_REPEAT", "2")):
        if name not in want:
            continue
        mp, bp = os.path.join(d, "manifest.jsonl"), os.path.join(d, "body_vectors.json")
        if not (os.path.exists(mp) and os.path.exists(bp)):
            print(f"[추가 데이터] {name}: 파일 없음 → 건너뜀 ({d})", flush=True)
            continue
        body.update({k: np.array(v, np.float32) for k, v in json.load(open(bp)).items()})
        by = {}
        for l in open(mp, encoding="utf-8"):
            r = json.loads(l)
            if r["spk"] not in body:
                continue
            try:
                r["ids"], r["pos"] = to_ids(r["text"])
            except Exception:
                continue
            if len(r["ids"]) + 2 < r["nf"] < 1400 and r["nf"] / len(r["ids"]) < 25:
                by.setdefault(int(r.get("band") or NMEL), []).append(r)
        for K, rows in sorted(by.items()):                    # 한 배치 안의 대역을 같게
            if len(rows) >= 50:
                for _ in range(int(os.environ.get(rep_env, rep_def))):
                    out.append((name, rows, K))
    for n, rows, K in out:
        print(f"[추가 데이터] {n}: {len(rows)}문장 · {K}대역", flush=True)
    return [g for g in out if g[1]]


def mixed_stream(tr, groups, frames, every=3):
    """스튜디오 배치(K=None)를 내고, every 번째마다 추가 묶음에서 한 배치(돌아가며)를 낸다 → (K, 배치)"""
    from soma_flow.training.legacy_train_v2 import batches
    its = [iter(()) for _ in groups]
    gi = 0
    for i, bb in enumerate(batches(tr, frames)):
        yield None, bb
        if groups and i % every == every - 1:
            g = gi % len(groups); gi += 1
            nb = next(its[g], None)
            if nb is None:
                its[g] = iter(batches(groups[g][1], frames)); nb = next(its[g])
            yield groups[g][2], nb
