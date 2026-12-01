"""v7 flow 디코더(PitchFlow + MelFlow) 학습. 말하는 법 모델 base_v7.pt 는 고정. 꺼져도 다시 실행하면 이어서.
사용: python -m soma_flow.training.train_flow [--dev cuda:0] [--eval-dev cuda:1] [--steps 60000]   (LUNA_GEN=v7 로 실행)

(이전 버전 모듈 train_flow2) 와 같은 손실(멜 flow + 음높이 곡선 flow + 발음 심판 CTC + 무음)·같은 데이터 섞기.
다른 점: 말하는 법 표현이 512차원 → flow 의 h·g 입구만 새로 만들고 나머지(본체 12층 등)는 이전 세대 flow 에서 이어받는다.
조절값·문맥은 Speaker7 안에 있는 입구를 그대로 쓴다(따로 덧붙이지 않음)."""
import argparse
import os
from soma_flow.paths import workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import random
import time

import numpy as np
import soundfile as sf
import torch

from soma_flow.synthesis.checkpoints import from_gen, gen, p as P_
from soma_flow.data.extra_sources import extra_groups, mixed_stream
from soma_flow.models.flow_mel import LF0_MU, LF0_SD
from soma_flow.training.legacy_train_v2 import CK, ROOT, collate, load_rows
from soma_flow.training.legacy_train_flow_v2 import LINES

from soma_flow.models.speaker_core import ProsodySampler, load_matching, load_speaker7, make_flowpair, n_params, qual_batch, states_batch, teacher7
from soma_flow.models import ssl_units as SU
import os

HERE = workdir("flow")
BASE7 = os.environ.get("LUNA_BASE_SPK") or os.path.join(CK, "base_v7.pt")      # V8: base_v8.pt
LOG, EVAL = os.path.join(HERE, "flow7_log.jsonl"), os.path.join(HERE, "flow7_eval_log.jsonl")
SMP = os.path.join(HERE, "samples")


def evaluate(M, P, mnorm, bnorm, val_body, eval_dev, step):
    from soma_flow.evaluation.judge import judge
    from soma_flow.synthesis.infer import soma_body_raw, synth_with
    P.eval()
    out = dict(step=step, t=time.strftime("%H:%M:%S"))
    samp = ProsodySampler(M)
    for who, braw, style in (("val", val_body, 2), ("soma", soma_body_raw(), 1)):
        waves, texts = [], []
        for i, (t, e, it) in enumerate(LINES):
            torch.manual_seed(i)
            w = synth_with(M, mnorm, bnorm, t, e, it, style, eval_dev, body_raw=braw, flow=P, dur_flow=samp, dur_temp=.7,
                           pitch_temp=.8, pitch_range=1.4)
            sf.write(os.path.join(SMP, f"flow7_{step:07d}_{who}{i}.wav"), w, 44100)
            waves.append(w); texts.append(t)
        torch.cuda.empty_cache()
        r = judge(waves, texts, eval_dev)
        out[f"{who}_mos"] = round(float(np.mean(r["mos"])), 3)
        out[f"{who}_cer"] = round(float(np.mean(r["cer"])), 3)
        out[f"{who}_heard"] = r["heard"][:3]
    P.train()
    open(EVAL, "a", encoding="utf-8").write(json.dumps(out, ensure_ascii=False) + "\n")
    print("[점검]", out, flush=True)

WAIT_FLAG = os.path.join(SOMA_DATA_ROOT, r"ts26_pending.flag")           # 새 014 TS26 데이터 준비(정제·멜·짝)가 끝날 때까지 기다림


def wait_new_data():
    import time as _t
    flags = [WAIT_FLAG, os.path.join(SOMA_DATA_ROOT, r"joint7_smoke_pending.flag")]   # TS26 준비 · 보코더 이어 학습 사전 시험
    while any(os.path.exists(f) for f in flags):
        print(f"[{_t.strftime('%H:%M')}] 준비를 기다립니다 ({[f for f in flags if os.path.exists(f)]})", flush=True)
        _t.sleep(300)


SVS_P = float(os.environ.get("LUNA_FLOW_SVS_P", "0"))      # V8: 음표가 붙은 노래(SVS) 배치를 섞을 확률(0 = v7 과 같음)
_SVS = {}


def _with_svs(it, body, frames):
    if SVS_P <= 0:
        yield from it
        return
    from soma_flow.training.train_speaker import svs_rows
    from soma_flow.training.legacy_train_v2 import batches
    if "rows" not in _SVS:
        _SVS["rows"] = svs_rows(body)
    rows = _SVS["rows"]
    rnd = random.Random(0); sb = iter(())
    for K, b in it:
        if rows and rnd.random() < SVS_P:
            nb = next(sb, None)
            if nb is None:
                sb = iter(batches(rows, frames)); nb = next(sb)
            yield 127, nb
        else:
            yield K, b


def _svs_notes(b, T, dev):
    if not any("notes" in r for r in b):
        return None
    nt = torch.zeros(len(b), T)
    for i, r in enumerate(b):
        if "notes" in r:
            z = np.load(r["notes"])
            for o0, o1, mm in zip(z["on"], z["off"], z["midi"]):
                nt[i, int(o0):int(o1)] = float(mm)
    return nt.to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--eval-dev", default="cuda:1")
    ap.add_argument("--frames", type=int, default=int(os.environ.get("LUNA_V7_FRAMES", "6000")))
    ap.add_argument("--steps", type=int, default=60000)
    a = ap.parse_args()
    wait_new_data()
    os.makedirs(SMP, exist_ok=True)
    dev = torch.device(a.dev)
    M, bs = load_speaker7(BASE7, dev)
    for p_ in M.parameters():
        p_.requires_grad_(False)
    mnorm = tuple(t.to(dev) for t in bs["mnorm"]); bnorm = tuple(t.to(dev) for t in bs["bnorm"])
    from soma_flow.models import controls as CTLM
    from soma_flow.models import context_embed as CXM
    CT, _ = CTLM.load(); cm, cs = bs["ctl_mean"].to(dev), bs["ctl_std"].to(dev)
    CX = CXM.load()
    pp = CXM.OUT.replace(".npz", "_prev.json")
    PREV = json.load(open(pp, encoding="utf-8")) if os.path.exists(pp) else {}

    def ctl_vec(b):
        B = len(b)
        v = torch.zeros(B, len(cm), device=dev); m = torch.zeros_like(v)
        for i, r in enumerate(b):
            x = CT.get(r["path"])
            if x is not None:
                v[i] = ((torch.tensor(x, device=dev) - cm) / cs).clamp(-4, 4); m[i] = 1
        m = m * (torch.rand(B, 1, device=dev) >= 0.25) * (torch.rand_like(m) >= 0.1)
        return torch.cat([v * m, m], 1)

    def ctx_vec(b):
        B = len(b)
        cur = torch.zeros(B, CXM.DIM); prv = torch.zeros(B, CXM.DIM); hp = torch.zeros(B, 1)
        for i, r in enumerate(b):
            e = CX.get(r.get("text"))
            if e is not None and random.random() >= 0.15:
                cur[i] = torch.from_numpy(e.astype(np.float32))
            pt = PREV.get(r.get("id"))
            if pt is not None and pt in CX and random.random() >= 0.3:
                prv[i] = torch.from_numpy(CX[pt].astype(np.float32)); hp[i] = 1
        return torch.cat([cur, prv, hp], 1).to(dev)

    CTC, SIL = None, os.environ.get("LUNA_FLOW_SIL", "1") == "1"
    CTC_W, SIL_W = float(os.environ.get("LUNA_FLOW_CTC_W", "0.05")), float(os.environ.get("LUNA_FLOW_SIL_W", "0.5"))
    if os.environ.get("LUNA_FLOW_CTC", "1") == "1":
        try:
            from soma_flow.models.phone_ctc import load as _ctc_load
            CTC = _ctc_load(dev)
            print("발음 심판 손실 켬", flush=True)
        except Exception as e:
            print("[발음 심판 없음]", repr(e), flush=True)

    UN = SU.Units() if SU.available() else None
    QU = UN                                              # 음질 점수(상태 값이 없어도 쓴다)
    if UN is not None and UN.S is None:
        UN = None
    print(f"목소리 상태 {'있음' if UN else '없음'}", flush=True)
    body = {k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(ROOT, "body_vectors.json"))).items()}
    rows = [r for r in load_rows() if r["spk"] in body]
    spk = sorted(body); val = set(spk[3::45])
    tr = [r for r in rows if r["spk"] not in val]
    val_body = body[sorted(val)[0]]
    P = make_flowpair(M.d).to(dev)
    lp, good = P_("flow2_latest.pt"), P_("flow2_good.pt")
    opt = torch.optim.AdamW([{"params": P.pitch.parameters(), "base": 2e-4}, {"params": P.mel.parameters(), "base": 1e-4}],
                            1e-4, betas=(.9, .99), weight_decay=1e-2)
    step, lr_scale = 0, [1.0]
    fresh = []
    # 말하기 + 노래 통합(기본 켬): 노래 커버가 이 멜 flow 본체를 공유. v6b 통합 flow 의 노래 입구를 이어받는다.
    from soma_flow.models import unified_flow as U
    SING = os.environ.get("LUNA_FLOW_SING", "1") == "1"
    SING_P = float(os.environ.get("LUNA_FLOW_SING_P", "0.4"))
    S = HEAD = SD = None
    if SING:
        S = U.tie(P.mel); HEAD = U.new_head(dev)
        opt.add_param_group({"params": U.sing_only_params(S), "base": 1e-4})
        opt.add_param_group({"params": list(HEAD.parameters()), "base": 1e-4})
        SD = U.SingData(bnorm, batch=int(os.environ.get("LUNA_FLOW_SING_BATCH", "6")), seed=1)
        print(f"노래 통합 켬: 노래 구절 {SD.n}개 · 확률 {SING_P}", flush=True)
    if os.path.exists(lp):
        s = torch.load(lp, map_location=dev)
        P.load_state_dict(s["P"]); opt.load_state_dict(s["opt"]); step = s["step"]; lr_scale[0] = s.get("lr_scale", 1.0)
        if SING and "S" in s:
            U.load_sing_matching(S, s["S"], M); HEAD.load_state_dict(s["H"])
        print("이어서:", step, flush=True)
    else:
        src = P_("flow2_joint.pt", from_gen()) if os.path.exists(P_("flow2_joint.pt", from_gen())) else P_("flow2_latest.pt", from_gen())
        if os.path.exists(src):
            src_s = torch.load(src, map_location=dev)
            fresh = load_matching(P, src_s["P"])
            if SING:
                if "S" in src_s:                                  # v6b 통합 flow 의 노래 입구·보조 머리
                    miss, bok = U.load_sing_matching(S, src_s["S"], M); HEAD.load_state_dict(src_s["H"])
                    print(f"노래 입구 ← 이전 세대 통합 flow · 새로 배우는 노래 층 {miss} · 몸 MLP {bok}", flush=True)
                else:
                    print("[경고] 이전 세대 flow 에 노래 입구가 없습니다(통합 전 세대) → 노래 입구는 새로 배움", flush=True)
            if SING and os.environ.get("LUNA_FLOW_BODY_FROM") == "v6b":        # V8: 베끼는 버릇이 없던 v6b 본체로 되돌림
                from soma_flow.training.init_flow_body import apply as _rb
                _rb(P, S, torch.load(P_("flow2_latest.pt", "v6b"), map_location=dev))
            print(f"이전 세대 flow({os.path.basename(src)})에서 시작 · 새로 배우는 층 {len(fresh)}개: "
                  f"{sorted({k.rsplit('.', 1)[0] for k in fresh})}", flush=True)
        else:
            print("이전 세대 flow 없음 → 처음부터", flush=True)
    print(f"파라미터 · 음높이 {n_params(P.pitch)}M · 멜 {n_params(P.mel)}M · 세대 {gen()}", flush=True)
    # 새 입구(h·g)는 무작위 시작이라 처음 3000단계는 입구만 빠르게 맞춘다(본체는 천천히) → 이어받은 본체가 흔들리지 않게
    fresh_set = {k for k in fresh}
    named = dict(P.named_parameters())
    warm_ids = {id(named[k]) for k in fresh_set if k in named}
    sched = lambda s: lr_scale[0] * min(1.0, s / 1000) * min(1.0, (20000 / max(s, 1)) ** .5)
    groups = extra_groups(body)
    logf = open(LOG, "a", encoding="utf-8"); t0 = time.time(); acc = [0., 0., 0.]; nbad = 0; best = 9e9
    sacc = {}
    allp = lambda: list(P.parameters()) + (U.sing_only_params(S) + list(HEAD.parameters()) if SING else [])

    def state():
        d = dict(P=P.state_dict(), opt=opt.state_dict(), step=step, lr_scale=lr_scale[0], base=BASE7, arch="v7")
        if SING:
            d.update(S=U.sing_only_state(S), H=HEAD.state_dict(), unified=True)
        return d

    def export_sing():
        if SING:
            U.export(S, U.singvc_path("_" + (gen() or "v7")), BASE7, lp, step)
            torch.save(dict(head=HEAD.state_dict()), U.singaux_path("_" + (gen() or "v7")))
    P.train()
    while step < a.steps:
        for K, b in _with_svs(mixed_stream(tr, groups, a.frames), body, a.frames):
            ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style = collate(b, mnorm, body, bnorm, dev)
            ntv = _svs_notes(b, x.shape[1], dev)
            if hasattr(M, "artic"):
                from soma_flow.articulatory import features as _AR
                M._artic_frames = _AR.batch(b, x.shape[1], dev)
            mean = torch.tensor([body[r["spk"]][-2] for r in b], device=dev)[:, None]
            sd = torch.tensor([max(body[r["spk"]][-1], .03) for r in b], device=dev)[:, None]
            lf = (pz * sd + mean - LF0_MU) / LF0_SD
            f0c = torch.stack([lf, vu * 2 - 1], -1).masked_fill(fpad[..., None], 0)
            from soma_flow.training.legacy_train_v6 import extras as _ex
            import soma_flow.training.legacy_train_v6 as _T6
            if _T6.FT is None:
                from soma_flow.models.acoustic import feat_table
                _T6.FT = feat_table()
            M._extra, M._ctl, M._ctx = _ex(b, dev), ctl_vec(b), ctx_vec(b)
            M._qual = qual_batch(QU, b, dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=torch.cuda.get_device_capability(dev)[0] >= 8):
                mu, h, g, kind, inp = teacher7(M, ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style, K=K,
                                               states=states_batch(UN, b, x.shape[1], dev, drop=0.2) if UN else None,
                                               notes=ntv)
                M._extra = M._ctl = M._ctx = M._qual = None
                if K:
                    x = torch.cat([x[..., :K], mu[..., K:].to(x.dtype)], -1)
                lm, x1h, tq = P.mel.loss(x.float(), mu, h, g, fpad, kind, inp, f0c, band=K, return_x1=True)
                wt = float(tq.clamp(min=0.3).mean())
                lc = torch.zeros((), device=dev)
                if CTC is not None:
                    from soma_flow.models.phone_ctc import ctc_loss as _ctc
                    xh = x1h.masked_fill(fpad[..., None], 0)
                    if K:
                        xh = xh.clone(); xh[..., K:] = 0
                    lc = _ctc(CTC, xh, ids, nx, ny)
                    lm = lm + CTC_W * lc * wt
                if SIL:
                    lv = x.float().mean(-1)
                    quiet = (lv < torch.quantile(lv[~fpad].float(), 0.12)) & (~fpad)
                    if quiet.any():
                        lm = lm + SIL_W * ((x1h - x.float()).clamp(min=0)[quiet] ** 2).mean() * wt
                lp_ = P.pitch.loss(f0c, mu, h, g, fpad, kind, inp)
                loss = lm + lp_
                if SING and random.random() < SING_P:
                    ls_, sp_ = U.sing_step(S, HEAD, SD.items(), mnorm, bnorm, dev)
                    loss = loss + ls_
                    for k_, v_ in sp_.items():
                        sacc[k_] = sacc.get(k_, 0.) + v_
                    sacc["n"] = sacc.get("n", 0) + 1
            if not torch.isfinite(loss):
                nbad += 1; continue
            for gr in opt.param_groups:
                gr["lr"] = gr["base"] * sched(step + 1)
            opt.zero_grad(set_to_none=True); loss.backward()
            if step < 3000 and warm_ids:                      # 이어받은 본체는 기울기를 줄여서
                for p_ in P.parameters():
                    if p_.grad is not None and id(p_) not in warm_ids:
                        p_.grad.mul_(0.2)
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(allp(), 1.0)):
                nbad += 1; continue
            opt.step(); step += 1; acc[0] += lm.item(); acc[1] += lp_.item(); acc[2] += float(lc)
            if step % 100 == 0:
                rec = dict(step=step, mel=round(acc[0] / 100, 4), pitch=round(acc[1] / 100, 4), ctc=round(acc[2] / 100, 4),
                           lr=round(1e-4 * sched(step), 7), skipped=nbad, sps=round(100 / (time.time() - t0), 2), t=time.strftime("%H:%M:%S"))
                if sacc.get("n"):
                    rec.update({k_: round(v_ / sacc["n"], 4) for k_, v_ in sacc.items() if k_ != "n"}); rec["sing_n"] = sacc["n"]
                sacc.clear()
                acc = [0., 0., 0.]; t0 = time.time(); logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
                tot = rec["mel"] + rec["pitch"]
                if step > 3000 and tot > best * 1.4 + .05 and os.path.exists(good):
                    s = torch.load(good, map_location=dev); P.load_state_dict(s["P"]); opt.load_state_dict(s["opt"]); step = s["step"]
                    if SING and "S" in s:
                        S.load_state_dict(s["S"], strict=False); HEAD.load_state_dict(s["H"])
                    lr_scale[0] *= .5
                    print(f"[붕괴 감지] → {step}단계로 되돌림, 학습률 x{lr_scale[0]}", flush=True)
                    continue
                best = min(best, tot)
                if step % 1000 == 0 and tot < best * 1.1:
                    torch.save(state(), good)
            if step % 2000 == 0:
                torch.save(state(), lp + ".tmp")
                os.replace(lp + ".tmp", lp)
                export_sing()
            if step % 5000 == 0:
                try:
                    evaluate(M, P, mnorm, bnorm, val_body, a.eval_dev, step)
                    if SING:
                        bs_ = {f"cfg{w}": U.body_sens(S, SD.items(), mnorm, bnorm, dev, cfg=w) for w in (1.0, 2.0)}
                        open(EVAL, "a", encoding="utf-8").write(json.dumps(dict(step=step, body_sens=bs_)) + chr(10))
                        print("[몸 민감도]", bs_, flush=True)
                except Exception as e:
                    print("[점검 실패]", repr(e), flush=True)
                    P.train()
            if step >= a.steps:
                break
    torch.save(state(), lp)
    export_sing()


if __name__ == "__main__":
    main()

