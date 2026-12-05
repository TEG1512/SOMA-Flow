"""물리 발성 기관 엔진(studio/physics.py) ↔ V8 발성 기관 입구(artic) 보정.

실측(11/27)으로 확인된 문제 두 가지를 고친다:
  1) 성도 길이(vtl): 물리 합성음을 추정기에 그대로 넣으면 저역 포먼트가 낮게 잡혀 24cm 상한에 붙는다(9.92→20.9, 11.9~15.9→24.0).
     → 추정하지 않는다. 물리 엔진은 자기 성도 길이를 '안다'(tract_cm_real). 그 차이를 사람 데이터 vtl 표준편차로 나눠 z 로.
  2) 비강(nasal): 물리 엔진의 비강 분기가 200~350Hz 에 반공명을 만들어 대역 차 지표와 부호가 반대(+4.17→+1.87→−0.26dB).
     → 연구개 열림 양(c['vel'] 평균)의 변화 × 보정 기울기(dB/열림)로 바꾼다. 기울기 크기는 실측 sweep 에서, 부호는 "열면 콧소리↑".
  나머지 3개(H1−H2·기울기·숨 섞임)는 실측에서 단조 반응이 확인돼 추정기 값을 쓰되, 합성 질감을 빼기 위해 '차분'만 쓴다.

최종 기관 상수 = 기준 앵커(기본: 학습 데이터 평균 0σ) + strength × (지금 설정 − 기준 물리 설정)  [정규화 z, ±4 클리핑]
사용: python -m soma_flow.articulatory.physics_bridge calibrate   (sweep → phys_calib.json, 소마 앵커 → soma_artic.json)
      python -m soma_flow.articulatory.physics_bridge check       (보정 후 단조성 시험)"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from soma_flow.articulatory import features as AR

CALIB = os.path.join(AR.OUT, "phys_calib.json")
ANCHOR = os.path.join(AR.OUT, "soma_artic.json")
TEXT = '아 에 이 오 우 어 으. 안녕하세요, 오늘 노래 불러 볼게요.'
CH = {n: i for i, n in enumerate(["vtl", "h1h2", "tilt", "aper", "nasal"])}     # AR.CLIP 순서
DEFAULT_NASAL_DB = 5.54                    # 실측 |(−0.26 − 4.17)/0.8| dB / 연구개 열림 1.0
DEFAULT_TENSE_DB = 6.70                    # 실측(220Hz '아') |(−0.41 − 3.61)/0.6| dB / 긴장 1.0, 긴장↑ = H1−H2↓
# 3) 성대 긴장(h1h2): 소마 음역(300Hz대)에서는 F1 < 2.2·f0 가드로 H1−H2 가 대부분 무효(0) → 긴장 올려도 Δz 0 (11/27 check).
#    → 물리 설정의 긴장 값(extra.tense_add) × 보정 기울기로 바꾼다. 기울기는 낮은 음 sweep 에서 재고, 못 재면 실측 기본값.
_C = {}


def _calib():
    if "c" not in _C:
        _C["c"] = json.load(open(CALIB, encoding="utf-8")) if os.path.exists(CALIB) else {}
        _C["c"].setdefault("nasal_db_per_vel", DEFAULT_NASAL_DB)
        _C["c"].setdefault("tense_db_per_unit", DEFAULT_TENSE_DB)
    return _C["c"]


def _tense(cfg):
    try:
        return float((cfg.get('extra') or {}).get('tense_add', 0.0))
    except (TypeError, ValueError):
        return 0.0


def soma_anchor(n=400):
    """소마 실제 녹음(soma_self)의 기관 상수 중앙값 (정규화 z). 없으면 None."""
    if os.path.exists(ANCHOR) and (not os.path.exists(AR.STATS) or os.path.getmtime(ANCHOR) >= os.path.getmtime(AR.STATS)):
        return np.array(json.load(open(ANCHOR))["const"], np.float32)        # 통계가 새로 계산되면 앵커도 다시
    st = AR._stats()
    if st is None:
        return None
    from soma_flow.models.ssl_units import all_rows
    ps = [r["path"] for r in all_rows() if r["src"] == "soma_self"]
    cs = []
    for p in ps[:: max(1, len(ps) // n)]:
        a = AR.get(p)
        if a is None:
            continue
        z = AR.norm(a, st)
        if ((z[:, 9] > .5) & (z[:, 0] != 0)).sum() >= 5:
            cs.append(AR.clip_const(z))
    if len(cs) < 10:
        return None
    c = np.median(np.stack(cs), 0).astype(np.float32)
    json.dump(dict(const=c.tolist(), n=len(cs), names=list(CH)), open(ANCHOR, "w"), indent=1)
    return c


def measure(cfg, text=TEXT):
    """물리 설정 → dict(z=추정기 기관 상수 z(5), tract=실제 성도 cm, vel=유성 구간 연구개 열림 평균, raw_nasal=dB)"""
    from soma_flow.physics import engine as P
    y, _U, _Ag, c, info = P.render(cfg, dict(mode='speak', text=text, seed=1, analyze=False))
    z = AR.from_audio(y)
    st = AR._stats()
    nasal_raw = float(np.median(z[(z[:, 9] > .5), 7])) * st["std"][7] + st["mean"][7] if (z[:, 9] > .5).any() else 0.0
    on = np.asarray(c['ps']) > .05 * max(float(np.max(c['ps'])), 1e-6)
    v = z[:, 9] > .5
    raw4 = z[:, 4] * st["std"][4] + st["mean"][4]
    hv = v & (np.abs(raw4) > 1e-3)        # 고음 가드가 무효(원값 0)로 둔 프레임 제외 — norm() 은 이 0 을 가리지 않는다
    h1h2_raw = float(np.median(raw4[hv])) if hv.any() else None
    on = np.asarray(c['ps']) > .05 * max(float(np.max(c['ps'])), 1e-6)
    tz = np.asarray(c.get('tense', []), np.float64)               # 엔진이 0~1 로 자른 뒤 실제로 쓴 긴장 (설정값은 잘려 무효일 수 있음)
    tense = float(tz[on[:len(tz)]].mean()) if len(tz) == len(on) and on.any() else _tense(cfg)
    return dict(z=AR.clip_const(z).astype(np.float32), tract=float(info['tract_cm_real']), tense=tense,
                h1h2_raw=h1h2_raw, h1h2_valid=float(hv.sum() / max(v.sum(), 1)),
                vel=float(np.mean(np.asarray(c['vel'])[on])) if on.any() else 0.0, raw_nasal=nasal_raw)


def delta(cur, ref):
    """보정된 기관 상수 차분 (z, 5)"""
    st = AR._stats()
    sd = np.array(st["std"], np.float32)
    d = cur["z"] - ref["z"]
    d[CH["vtl"]] = (cur["tract"] - ref["tract"]) / sd[0]                              # 1) 성도 길이: 물리 값 그대로
    d[CH["nasal"]] = _calib()["nasal_db_per_vel"] * (cur["vel"] - ref["vel"]) / sd[7]  # 2) 비강: 열림 양 × 보정 기울기
    d[CH["h1h2"]] = -_calib()["tense_db_per_unit"] * (cur["tense"] - ref["tense"]) / sd[4]   # 3) 긴장↑ → H1−H2↓
    return d


_REF = {}


def phys_const(cfg, strength=1.0, text=TEXT, baseline="center"):
    """물리 탭 설정 → V8 입구에 넣을 기관 상수 (5,) z. 정보 dict 도 함께.
    baseline='center'(기본): 학습 데이터 평균(0σ) + (지금 설정 − 평균 물리 기본 설정) 차분
    baseline='soma'        : 소마 앵커 + (지금 설정 − 소마 물리 기본 설정) 차분"""
    if AR._stats() is None:
        return None, {}
    base_key = "soma" if baseline == "soma" else "center"
    key = (text, base_key)
    if key not in _REF:
        ref_cfg = {'base': 'soma'} if base_key == "soma" else {'base': 'default'}
        _REF[key] = measure(ref_cfg, text)
    ref = _REF[key]
    cur = measure(cfg, text)
    d = delta(cur, ref)
    if base_key == "center":
        base = np.zeros(5, np.float32)
        anc_name = "center_0sigma"
    else:
        anc = soma_anchor()
        base = anc if anc is not None else ref["z"]
        anc_name = "soma_self" if anc is not None else "phys_ref"
    out = np.clip(base + strength * d, -4, 4)
    return out, dict(anchor=anc_name, baseline=base_key, delta=[round(float(x), 3) for x in d],
                     tract_cm=round(cur["tract"], 2), vel=round(cur["vel"], 3))


def _sweep(path, vals, text):
    rows = []
    for v in vals:
        cfg = {'base': 'soma'}
        cur = cfg
        for k in path[:-1]:
            cur = cur.setdefault(k, {})
        cur[path[-1]] = v
        rows.append((v, measure(cfg, text)))
    return rows


def cmd_calibrate(a):
    _C.clear()
    rows = _sweep(["extra", "nasal_add"], [0.0, 0.2, 0.4, 0.6, 0.8], a.text)
    vel = np.array([m["vel"] for _, m in rows]); nr = np.array([m["raw_nasal"] for _, m in rows])
    slope = float(np.polyfit(vel, nr, 1)[0]) if np.ptp(vel) > 1e-3 else -DEFAULT_NASAL_DB
    g = max(abs(slope), 1.0)
    c = dict(nasal_db_per_vel=g, nasal_measured_slope=slope,
             nasal_sweep=[dict(nasal_add=v, vel=round(m["vel"], 3), raw_nasal_db=round(m["raw_nasal"], 2)) for v, m in rows],
             note="추정기 nasal 은 물리 비강 분기와 부호가 반대 → 크기만 쓰고 부호는 '열림↑ = 콧소리↑'")
    # 성대 긴장 기울기: 소마 음역에선 H1−H2 가 가드로 대부분 무효 → 음높이 0.7배(약 210Hz)에서 실제 적용 긴장 대비 H1−H2 기울기
    tr = []
    for t in [-0.4, -0.2, 0.0, 0.2]:
        cfg = {'base': 'soma', 'extra': {'tense_add': t, 'f0_scale': 0.7}}
        m = measure(cfg, a.text)
        tr.append(dict(tense_add=t, tense=round(m["tense"], 3), h1h2_raw_db=None if m["h1h2_raw"] is None else round(m["h1h2_raw"], 2),
                       valid=round(m["h1h2_valid"], 3)))
    ok = [r for r in tr if r["h1h2_raw_db"] is not None and r["valid"] >= .1]
    ts = np.array([r["tense"] for r in ok]); hs = np.array([r["h1h2_raw_db"] for r in ok])
    tslope = float(np.polyfit(ts, hs, 1)[0]) if len(ok) >= 3 and np.ptp(ts) > 1e-3 else None
    c["tense_db_per_unit"] = max(-tslope, 1.0) if tslope is not None and tslope < 0 else DEFAULT_TENSE_DB
    c["tense_measured_slope"] = tslope
    c["tense_sweep"] = tr
    c["tense_note"] = "기울기가 음수(긴장↑=H1−H2↓)로 재지면 그 크기, 아니면 220Hz 실측 기본값 6.70"
    json.dump(c, open(CALIB, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("긴장 보정:", json.dumps(tr, ensure_ascii=False), f"실측 기울기 {tslope} → 사용 {c['tense_db_per_unit']:.2f} dB", flush=True)
    _C["c"] = c
    anc = soma_anchor()
    print("비강 보정:", json.dumps(c["nasal_sweep"], ensure_ascii=False), f"실측 기울기 {slope:+.2f} dB → 사용 +{g:.2f}", flush=True)
    print("소마 앵커:", None if anc is None else np.round(anc, 3).tolist(), flush=True)
    cmd_check(a)


def cmd_check(a):
    """보정 후: 성도 길이·비강·긴장·숨 섞임을 바꿨을 때 해당 상수가 단조로 움직이는가"""
    tests = [("성도 길이", ["body", "tract_cm"], [10.0, 12.0, 14.0, 16.0], "vtl", +1),
             ("비강", ["extra", "nasal_add"], [0.0, 0.4, 0.8], "nasal", +1),
             ("성대 긴장", ["extra", "tense_add"], [-0.3, 0.0, 0.3], "h1h2", -1)]
    ref = measure({'base': 'soma'}, a.text)
    rep = {}
    for name, path, vals, ch, sign in tests:
        ys = []
        for v, m in _sweep(path, vals, a.text):
            ys.append(float(delta(m, ref)[CH[ch]]))
        dif = np.diff(ys) * sign
        ok = bool((dif > 0).all())
        rep[name] = dict(values=vals, z=[round(y, 3) for y in ys], monotonic=ok)
        print(f"  {name:6s} {vals} → {ch} Δz {np.round(ys, 3).tolist()}  {'단조 OK' if ok else '단조 아님!'}", flush=True)
    json.dump(rep, open(os.path.join(AR.OUT, "phys_check.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "check"])
    ap.add_argument("--text", default=TEXT)
    a = ap.parse_args()
    dict(calibrate=cmd_calibrate, check=cmd_check)[a.cmd](a)
