"""커버 보컬이 구간별로 원곡 음색으로 뒤집히는지 2초 창으로 잰다(ECAPA).
기준 화자 임베딩 = 시험곡(및 같은 곡의 다른 버전)을 제외한 다른 곡 커버 보컬들의 평균 (또는 --ref-dir 지정 폴더).
사용: python -m soma_flow.evaluation.cover_flip <커버 폴더> [<비교할 soma_vocal.wav> ...] [--ref-dir <폴더>] [--exclude-song ID] [--dev cuda:1]"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
import torch

from soma_flow.paths import COVERS_DIR, SOMA_DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from soma_flow.evaluation.cover_diag import load

C = os.path.join(COVERS_DIR)


def song_id_from_name(name):
    """'yt_<11자>_...' 또는 '<11자>_v8' 폴더 이름에서 YouTube 곡 ID(11자)를 추출한다."""
    bn = os.path.basename(str(name).rstrip("\\/"))
    m = re.match(r"^yt_([A-Za-z0-9_-]{11})(?:_|$)", bn)
    if m:
        return m.group(1)
    m2 = re.match(r"^([A-Za-z0-9_-]{11})_(?:v\d|gen|rvc)", bn)
    return m2.group(1) if m2 else None


def _env_corr(p1, p2, sr=16000, hop=1600):
    """두 보컬 파일의 100ms RMS 음량 윤곽 상관계수(동일 곡 판정용)."""
    a, b = load(p1, sr), load(p2, sr)
    n = min(len(a), len(b)) // hop * hop
    if n < hop * 20:
        return 0.0
    ea = np.sqrt((a[:n].reshape(-1, hop) ** 2).mean(1))
    eb = np.sqrt((b[:n].reshape(-1, hop) ** 2).mean(1))
    if ea.std() < 1e-6 or eb.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(ea, eb)[0, 1])


def filter_reference_vocals(ref_vocal_path, covers_dir=C, extra_excludes=(), evaluated_paths=(), include_test=False, ref_dir=None):
    """기준 화자 임베딩용 보컬 목록에서 시험곡(같은 곡의 모든 버전)과 평가 대상 파일을 제외한다.
    ref_dir 가 지정되면 해당 폴더 안의 *.wav 를 사용한다.
    반환: (사용할 보컬 wav 목록, 제외된 폴더명 목록, 제외된 곡 ID 목록)."""
    if ref_dir:
        all_vocals = sorted(glob.glob(os.path.join(ref_dir, "*.wav")))
    else:
        all_vocals = sorted(glob.glob(os.path.join(covers_dir, "yt_*", "soma_vocal.wav")))
    if include_test:
        return all_vocals, [], []

    excl_ids = set()
    excl_tokens = []
    for tok in extra_excludes:
        tok = str(tok).strip()
        if not tok:
            continue
        vid = song_id_from_name(tok)
        if vid:
            excl_ids.add(vid)
        elif len(tok) == 11 and re.fullmatch(r"[A-Za-z0-9_-]{11}", tok):
            excl_ids.add(tok)
        else:
            excl_tokens.append(tok)

    if ref_vocal_path:
        for part in os.path.normpath(os.path.abspath(ref_vocal_path)).split(os.sep):
            vid = song_id_from_name(part)
            if vid:
                excl_ids.add(vid)

    if ref_vocal_path and os.path.exists(ref_vocal_path):
        ref_dur = sf.info(ref_vocal_path).duration
        checked_vid = set(excl_ids)
        for vp in all_vocals:
            d = os.path.dirname(vp)
            dn = os.path.basename(vp) if ref_dir else os.path.basename(d)
            vid = song_id_from_name(dn)
            if vid and vid in checked_vid:
                continue
            cand = vp if ref_dir else os.path.join(d, "stems_hq", "vocals_dry.wav")
            if not os.path.exists(cand):
                cand = vp
            try:
                cdur = sf.info(cand).duration
            except Exception:
                continue
            if abs(cdur - ref_dur) <= 1.0:
                if vid:
                    checked_vid.add(vid)
                try:
                    same = os.path.samefile(ref_vocal_path, cand)
                except Exception:
                    same = False
                if same or _env_corr(ref_vocal_path, cand) > 0.85:
                    if vid:
                        excl_ids.add(vid)
                    else:
                        excl_tokens.append(dn)

    eval_abs = {os.path.normcase(os.path.abspath(p)) for p in evaluated_paths if p}
    used, excl_dirs = [], []
    for vp in all_vocals:
        dn = os.path.basename(vp) if ref_dir else os.path.basename(os.path.dirname(vp))
        vid = song_id_from_name(dn)
        vp_abs = os.path.normcase(os.path.abspath(vp))
        drop = (vp_abs in eval_abs) or (vid in excl_ids) or any(tok in dn for tok in excl_tokens)
        if drop:
            excl_dirs.append(dn)
        else:
            used.append(vp)
    return used, excl_dirs, sorted(excl_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("vocals", nargs="*")
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--ref-dir", default=None, help="기준 화자 보컬 wav 폴더(같은 기준점의 다른 곡 보컬들)")
    ap.add_argument("--exclude-song", default="", help="추가로 제외할 곡 ID/폴더명 (쉼표 구분)")
    ap.add_argument("--include-test-ref", action="store_true", help="시험곡을 제외하지 않는 구 기준선 사용")
    a = ap.parse_args()
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    ec = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": a.dev},
                                        savedir=os.path.join(SOMA_DATA_ROOT, r"v6_mel\stream\_ecapa"), local_strategy=LocalStrategy.COPY)

    def emb(w):
        with torch.inference_mode():
            e = ec.encode_batch(torch.from_numpy(np.asarray(w, np.float32))[None].to(a.dev)).squeeze()
        return torch.nn.functional.normalize(e.float(), dim=0).cpu().numpy()

    ref_p = os.path.join(a.dir, "stems_hq", "vocals_dry.wav")
    vs = a.vocals or [os.path.join(a.dir, "soma_vocal.wav")]
    extra = [x for x in a.exclude_song.split(",") if x.strip()]
    ref_paths, excl_dirs, excl_ids = filter_reference_vocals(
        ref_p, covers_dir=C, extra_excludes=extra, evaluated_paths=vs,
        include_test=a.include_test_ref, ref_dir=a.ref_dir,
    )
    refs = []
    for p in ref_paths:
        y = load(p); L = 4 * 16000
        for s in range(0, len(y) - L, L * 3):
            if np.sqrt((y[s:s + L] ** 2).mean()) > 0.02:
                refs.append(emb(y[s:s + L]))
    if not refs:
        raise RuntimeError("기준 화자 임베딩을 계산할 참조 커버가 없습니다")
    soma = np.mean(refs, 0); soma /= np.linalg.norm(soma)
    print(f"기준선: 참조 보컬 {len(ref_paths)}개({len(refs)}구간) · 제외 {len(excl_dirs)}개 {excl_ids}", flush=True)
    o = load(ref_p)
    W = int(a.win * 16000)
    res = {}
    for vp in vs:
        c = load(vp); n = min(len(o), len(c)); rows = []
        for s in range(0, n - W, W):
            if np.sqrt((o[s:s + W] ** 2).mean()) < 0.01 or np.sqrt((c[s:s + W] ** 2).mean()) < 0.005:
                continue
            eo, e = emb(o[s:s + W]), emb(c[s:s + W])
            rows.append(dict(t=s // 16000, orig=round(float(e @ eo), 3), soma=round(float(e @ soma), 3)))
        flips = [r for r in rows if r["orig"] > r["soma"]]
        res[vp] = dict(windows=len(rows), flips=len(flips), flip_at=[r["t"] for r in flips],
                       mean_orig=round(float(np.mean([r["orig"] for r in rows])), 3),
                       mean_soma=round(float(np.mean([r["soma"] for r in rows])), 3),
                       ref_used_dirs=len(ref_paths), ref_excluded_ids=excl_ids, ref_excluded_dirs=excl_dirs,
                       ref_segments=len(refs), rows=rows)
        print(f"{vp}\n  구간 {len(rows)} · 뒤집힘 {len(flips)} {res[vp]['flip_at']} · 원곡닮음 평균 {res[vp]['mean_orig']} · 기준닮음 평균 {res[vp]['mean_soma']}", flush=True)
    json.dump(res, open(os.path.join(a.dir, "flip_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


if __name__ == "__main__":
    main()
