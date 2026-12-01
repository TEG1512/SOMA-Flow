"""v7 끝단 이어 학습: MelFlow ↔ BigVGAN 을 '함께' 미세조정한다. 꺼져도 다시 실행하면 이어서.
사용: python -m soma_flow.training.train_joint_vocoder [--dev cuda:0] [--eval-dev cuda:1] [--steps 20000]   (LUNA_GEN=v7)

예전(vocft): flow 가 그린 멜을 저장해 두고 보코더만 그 멜에 맞췄다 → flow 는 보코더가 무엇을 싫어하는지 모른다.
여기서는 한 단계마다
  1) 말하는 법 v7(고정)을 정답 정렬·정답 음높이로 돌려 조건을 만들고
  2) MelFlow 로 잡음에서 멜을 그린다(앞 단계들은 기울기 없이, 마지막 단계만 기울기를 남김)
  3) 그 멜의 한 조각(0.37초)을 BigVGAN 에 넣어 실제 녹음 파형과 비교(다중 해상도 멜 L1 + MPD·CQT 적대 + 특징 매칭)
  4) 보코더는 그대로 학습, flow 는 파형 손실의 기울기를 λ(--flow-w) 만큼 받고 + 원래 flow matching 손실로 제자리를 지킨다.
→ flow 가 '보코더가 사람 소리로 바꾸기 쉬운 멜'을 그리게 되고, 보코더는 'flow 멜의 버릇'을 사람 소리로 바꾼다.
파형 정답: 보코더 짝 데이터(vocft_*/*.npz 의 wav, 정답 멜과 프레임이 맞게 잘린 실제 녹음)."""
import argparse
import os
from soma_flow.paths import COVERS_DIR, workdir, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import random
import shutil
import sys
import time

import numpy as np
import soundfile as sf
import torch

from soma_flow.synthesis.checkpoints import from_gen, gen, p as P_, vocft_data
from soma_flow.models.flow_mel import LF0_MU, LF0_SD
from soma_flow.training.legacy_train_v2 import CK, ROOT, collate, load_rows
from soma_flow.models.vocoder import BV_DIR, NAME

from soma_flow.models.speaker_core import ProsodySampler, load_speaker7, make_flowpair, qual_batch, states_batch, teacher7
from soma_flow.models import ssl_units as SU
import os

HERE = workdir("flow")
BASE7 = os.environ.get("LUNA_BASE_SPK") or os.path.join(CK, "base_v7.pt")      # V8: base_v8.pt
LOG, EVAL = os.path.join(HERE, "joint7_log.jsonl"), os.path.join(HERE, "joint7_eval_log.jsonl")
SMP = os.path.join(HERE, "samples")
SEG_F = 32
LINES = [("어? 잠깐만, 이거 뭐야? 진짜 대박인데~", 1), ("아니 근데 이건 좀 아니지 않아?", 0), ("와, 채팅 고마워~ 다들 밥은 먹었어?", 1),
         ("안녕하세요, 저는 소마예요.", 0), ("헐, 방금 그거 봤어? 나 완전 놀랐잖아!", 1), ("그니까, 내 말이 그 말이야. 그치~", 0)]


class GradScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s):
        ctx.s = s
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.s, None


def pair_index():
    """id → 파형 npz 경로 (여러 세대 짝 데이터 폴더를 모두 본다, 앞의 것이 우선)"""
    dirs = []
    for g in (from_gen(), "v6b", "v6a", "v6", "v5", ""):
        d = vocft_data(g)
        if d not in dirs:
            dirs.append(d)
    for extra in os.environ.get("SOMA_VOCFT_EXTRA", "").split(","):
        if extra.strip():
            dirs.append(extra.strip())
    idx = {}
    for d in dirs:
        mp = os.path.join(d, "manifest.jsonl")
        if not os.path.exists(mp):
            continue
        for l in open(mp, encoding="utf-8"):
            r = json.loads(l)
            if r["id"] not in idx and os.path.exists(r["path"]):
                idx[r["id"]] = r["path"]
    return idx

WAIT_FLAG = os.path.join(SOMA_DATA_ROOT, r"ts26_pending.flag")           # 새 014 TS26 데이터 준비(정제·멜·짝)가 끝날 때까지 기다림


def wait_new_data():
    import time as _t
    while os.path.exists(WAIT_FLAG):
        print(f"[{_t.strftime('%H:%M')}] TS26 데이터 준비를 기다립니다 ({WAIT_FLAG})", flush=True)
        _t.sleep(300)


def main():
    _gate = os.path.join(COVERS_DIR, "_ab", "S3_GATE")
    _t0 = time.time()
    while os.path.exists(_gate) and time.time() - _t0 < 3 * 3600:      # S2 직후 커버 비교가 GPU 를 쓰는 동안 대기(최대 3시간)
        print("[S3 대기] S2 커버 비교가 끝나길 기다립니다", flush=True); time.sleep(60)
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--eval-dev", default="cuda:1")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=int(os.environ.get("LUNA_JOINT_BATCH", "2")))
    ap.add_argument("--lr-g", type=float, default=2e-5)
    ap.add_argument("--lr-f", type=float, default=1e-5)
    ap.add_argument("--flow-w", type=float, default=0.1, help="파형 손실 기울기가 flow 로 가는 비율")
    ap.add_argument("--nfe", type=int, default=6, help="학습 중 멜을 그릴 단계 수(마지막 단계만 기울기)")
    ap.add_argument("--max-nf", type=int, default=600)
    a = ap.parse_args()
    wait_new_data()
    os.makedirs(SMP, exist_ok=True)
    dev = torch.device(a.dev)
    if dev.type == "cuda":
        _vf = float(os.environ.get("LUNA_VRAM_FRAC", "0.86"))       # Windows 공유 GPU 메모리(PCIe 스왑) 넘침 방지
        if 0.3 <= _vf < 1.0:
            torch.cuda.set_per_process_memory_fraction(_vf, dev)
    sys.path.insert(0, BV_DIR)
    import bigvgan
    from discriminators import MultiPeriodDiscriminator, MultiScaleSubbandCQTDiscriminator
    from huggingface_hub import hf_hub_download
    from loss import MultiScaleMelSpectrogramLoss, discriminator_loss, feature_loss, generator_loss

    M, bs = load_speaker7(BASE7, dev)
    for p_ in M.parameters():
        p_.requires_grad_(False)
    mnorm = tuple(t.to(dev) for t in bs["mnorm"]); bnorm = tuple(t.to(dev) for t in bs["bnorm"])
    P = make_flowpair(M.d).to(dev)
    fl = P_("flow2_latest.pt")
    fs = torch.load(fl, map_location="cpu")
    P.load_state_dict(fs["P"])
    pre = P_("flow2_prejoint.pt")
    if not os.path.exists(pre):
        shutil.copy(fl, pre)                                  # 이어 학습 전 flow 보관(비교·되돌리기용)
    for p_ in P.pitch.parameters():
        p_.requires_grad_(False)                              # 음높이 곡선은 정답을 쓰므로 고정
    # 노래도 같은 멜 flow 본체 + 같은 보코더로(통합 모델). 노래 입구는 flow 학습에서 배운 값 고정.
    from soma_flow.models import unified_flow as U
    S = None
    if "S" in fs and os.environ.get("LUNA_JOINT_SING", "1") == "1":
        S = U.tie(P.mel, fs["S"]); U.load_sing_matching(S, fs["S"], M)
        for p_ in U.sing_only_params(S):
            p_.requires_grad_(False)
    fs = {k: fs[k] for k in ("step", "opt", "H") if k in fs}  # 큰 텐서(P·S)는 메모리에서 해제

    G = bigvgan.BigVGAN.from_pretrained(NAME, use_cuda_kernel=False)
    h = G.h
    G = G.to(dev).train()
    mpd, mrd = MultiPeriodDiscriminator(h).to(dev), MultiScaleSubbandCQTDiscriminator(h).to(dev)
    og = torch.optim.AdamW([{"params": G.parameters(), "lr": a.lr_g}, {"params": P.mel.parameters(), "lr": a.lr_f}],
                           a.lr_g, betas=(h.adam_b1, h.adam_b2))
    od = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), a.lr_g, betas=(h.adam_b1, h.adam_b2))
    lp = P_("joint_latest.pt")
    step = 0
    if os.path.exists(lp):
        s = torch.load(lp, map_location="cpu")
        G.load_state_dict(s["G"]); mpd.load_state_dict(s["mpd"]); mrd.load_state_dict(s["mrd"]); P.load_state_dict(s["P"])
        og.load_state_dict(s["og"]); od.load_state_dict(s["od"]); step = s["step"]
        del s; torch.cuda.empty_cache()
        print("이어서:", step, flush=True)
    else:
        src = None
        for g in (from_gen(), "v6b", "v6a"):
            for nm in ("joint_latest.pt", "vocft_latest.pt"):        # V8: 이전 세대가 이어 학습한 보코더(joint)가 있으면 그것부터
                c = P_(nm, g)
                if os.path.exists(c) and g:
                    src = c; break
            if src:
                break
        if src:
            s = torch.load(src, map_location="cpu")
            G.load_state_dict(s["G"]); mpd.load_state_dict(s["mpd"]); mrd.load_state_dict(s["mrd"])
            print(f"보코더·판별기: {os.path.basename(src)} ({s['step']}단계)에서 시작", flush=True)
        else:
            do = torch.load(hf_hub_download(NAME, "bigvgan_discriminator_optimizer.pt"), map_location="cpu")
            mpd.load_state_dict(do["mpd"]); mrd.load_state_dict(do["mrd"])
            del do; torch.cuda.empty_cache()
            print("보코더: NVIDIA 원본에서 시작", flush=True)
    melloss = MultiScaleMelSpectrogramLoss(sampling_rate=h.sampling_rate)
    SING_P = float(os.environ.get("LUNA_JOINT_SING_P", "0.4"))
    SDJ = U.SingData(bnorm, batch=a.batch, seed=2, need_wav=True) if S is not None else None
    if SDJ is not None:
        print(f"노래 파형 이어 학습 켬: 구절 {SDJ.n}개 · 확률 {SING_P}", flush=True)

    UN = SU.Units() if SU.available() else None
    QU = UN
    if UN is not None and UN.S is None:
        UN = None
    body = {k: np.array(v, np.float32) for k, v in json.load(open(os.path.join(ROOT, "body_vectors.json"))).items()}
    pidx = pair_index()
    rows = [r for r in load_rows() if r["spk"] in body and r["id"] in pidx and SEG_F + 2 < r["nf"] < a.max_nf]
    print(f"파형 정답이 있는 문장 {len(rows)}개", flush=True)
    if len(rows) < 100:
        sys.exit("보코더 짝 데이터(파형)가 부족합니다 — (이전 버전 모듈 vocft_prep) 를 먼저 실행하세요")
    import soma_flow.training.legacy_train_v6 as T6
    from soma_flow.models.acoustic import feat_table
    T6.FT = feat_table()

    def evaluate():
        from soma_flow.evaluation.judge import judge
        from soma_flow.synthesis.infer import synth_with
        import soma_flow.synthesis.infer as I
        P.eval(); G.eval()
        cap = []
        orig = I.vocode
        I.vocode = lambda m, d: (cap.append(m.detach().float()), np.zeros(1024, np.float32))[1]
        try:
            samp = ProsodySampler(M)
            if hasattr(M, "with_note"):
                from soma_flow.models.speaker import ProsodySampler8
                samp = ProsodySampler8(M)
            for i, (t, e) in enumerate(LINES):
                torch.manual_seed(i)
                synth_with(M, mnorm, bnorm, t, e, 1, "anime", a.dev, flow=P, dur_flow=samp, dur_temp=.6, pitch_temp=.8,
                           pitch_range=1.6, clean=False)
        finally:
            I.vocode = orig
        ws = []
        with torch.inference_mode():
            for i, m in enumerate(cap):
                w = G(m[None].to(dev)).float()[0, 0].cpu().numpy()
                w = w / max(1e-4, np.abs(w).max()) * .9
                sf.write(os.path.join(SMP, f"joint7_{step:06d}_{i}.wav"), w, 44100); ws.append(w)
        P.train(); G.train()
        torch.cuda.empty_cache()
        r = judge(ws, [t.replace("~", "") for t, _ in LINES], a.eval_dev)
        rec = dict(step=step, mos=round(float(np.mean(r["mos"])), 3), cer=round(float(np.mean(r["cer"])), 3), heard=r["heard"][:3],
                   t=time.strftime("%H:%M:%S"))
        open(EVAL, "a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("[점검]", rec, flush=True)

    def save():
        st = dict(G=G.state_dict(), mpd=mpd.state_dict(), mrd=mrd.state_dict(), P=P.state_dict(), og=og.state_dict(),
                  od=od.state_dict(), step=step)
        torch.save(st, lp + ".tmp"); os.replace(lp + ".tmp", lp)
        torch.save(dict(G=G.state_dict(), step=step), P_("bigvgan_ft.pt") + ".tmp"); os.replace(P_("bigvgan_ft.pt") + ".tmp", P_("bigvgan_ft.pt"))
        d = dict(P=P.state_dict(), step=fs["step"] + step, joint_steps=step, base=BASE7, arch="v7", lr_scale=1.0, opt=fs.get("opt"))
        if S is not None:
            d.update(S=U.sing_only_state(S), H=fs.get("H"), unified=True)
        jf = P_("flow2_joint.pt")                     # 통합 flow 원본(fl)은 덮어쓰지 않는다
        torch.save(d, jf + ".tmp")
        os.replace(jf + ".tmp", jf)
        if S is not None:
            U.export(S, U.singvc_path("_" + (gen() or "v7")), BASE7, P_("flow2_joint.pt"), fs["step"] + step)

    if step == 0:
        try:
            evaluate()
        except Exception as e:
            print("[점검 실패]", repr(e), flush=True)
    rnd = random.Random(step)
    logf = open(LOG, "a", encoding="utf-8"); t0 = time.time(); acc = {}
    bf16 = torch.cuda.get_device_capability(dev)[0] >= 8
    def sing_joint():
        """노래 한 배치: 원곡 보컬 내용 → 통합 멜 flow(마지막 단계만 기울기) → 같은 보코더 → 실제 노래 파형과 비교"""
        _, ST = U._sing()
        its = SDJ.items()
        x, c, f, l, bvv, pad, band = ST.collate(its, mnorm, bnorm, dev)
        if getattr(S, "art", None) is not None:        # S2 와 같게 기관 상수 (15% 끔)
            aa = ST.art_batch(its, dev)
            S._art = aa * (torch.rand(aa.shape[0], 1, device=dev) >= U.SING_ARTIC_P_NONE).float()
        gg = S.cond(bvv)
        with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
            with torch.no_grad():
                xs = torch.randn_like(x) * 0.667
                ts = torch.linspace(0, 1, a.nfe + 1, device=dev)
                for i in range(a.nfe - 1):
                    xs = xs + (ts[i + 1] - ts[i]) * S(xs, ts[i].expand(x.shape[0]), c, f, l, gg, pad)
            v = S(xs, ts[-2].expand(x.shape[0]), c, f, l, gg, pad)
            xh = (xs + (ts[-1] - ts[-2]) * v).float()
            fm = ST.flow_loss_xhat(S, x, c, f, l, bvv, pad, band)[0]
        S._art = None
        segs, wsegs = [], []
        for i, it in enumerate(its):
            r = it["row"]; d = np.load(r["path"]); w = d["wav"].astype(np.float32)
            w = w / 32767 if np.abs(w).max() > 2 else w
            L = int((~pad[i]).sum())
            # item() 은 crop 시작점을 돌려주지 않으므로 멜 구간을 다시 맞춘다: 원본 멜과 비교해 시작점을 찾는다
            st0 = int(it["st"]) if "st" in it else _find(d["mel"].astype(np.float32), it["mel"].numpy())
            s0 = rnd.randrange(0, max(1, L - SEG_F))
            segs.append(s0); ww = w[(st0 + s0) * 512:(st0 + s0 + SEG_F) * 512]
            wsegs.append(torch.from_numpy(np.pad(ww, (0, SEG_F * 512 - len(ww))).copy()))
        y = torch.stack(wsegs).to(dev)[:, None]
        mel = GradScale.apply(xh, a.flow_w) * mnorm[1] + mnorm[0]
        mseg = torch.stack([torch.nn.functional.pad(mel[i, s0:s0 + SEG_F], (0, 0, 0, max(0, SEG_F - mel[i, s0:s0 + SEG_F].shape[0])))
                            for i, s0 in enumerate(segs)]).transpose(1, 2)
        return y, G(mseg), fm

    def _find(full, crop):
        if len(full) == len(crop):
            return 0
        n = len(crop)
        k = min(8, n)
        dd = [np.abs(full[s:s + k] - crop[:k]).mean() for s in range(0, len(full) - n + 1)]
        return int(np.argmin(dd))

    oom_skip = 0
    _vram_hi = int(0.78 * torch.cuda.get_device_properties(dev).total_memory) if dev.type == "cuda" else 0
    while step < a.steps:
        try:
            if SDJ is not None and rnd.random() < SING_P:
                y, yh, l_fm = sing_joint()
                od.zero_grad(set_to_none=True)
                r1, g1, _, _ = mpd(y, yh.detach()); r2, g2, _, _ = mrd(y, yh.detach())
                ld = discriminator_loss(r1, g1)[0] + discriminator_loss(r2, g2)[0]
                ld.backward(); torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), h.clip_grad_norm); od.step()
                og.zero_grad(set_to_none=True)
                lm = melloss(y, yh) * h.lambda_melloss
                r1, g1, f1r, f1g = mpd(y, yh); r2, g2, f2r, f2g = mrd(y, yh)
                lg = lm + generator_loss(g1)[0] + generator_loss(g2)[0] + feature_loss(f1r, f1g) + feature_loss(f2r, f2g)
                tot = lg + l_fm
                if not torch.isfinite(tot):
                    continue
                tot.backward()
                torch.nn.utils.clip_grad_norm_(G.parameters(), h.clip_grad_norm)
                torch.nn.utils.clip_grad_norm_(P.mel.parameters(), 1.0)
                og.step()
                for k, vv in (("sing_mel", lm.item() / h.lambda_melloss), ("sing_fm", l_fm.item())):
                    acc[k] = acc.get(k, 0) + vv
                continue
            b = rnd.sample(rows, a.batch)
            ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style = collate(b, mnorm, body, bnorm, dev)
            mean = torch.tensor([body[r["spk"]][-2] for r in b], device=dev)[:, None]
            sd = torch.tensor([max(body[r["spk"]][-1], .03) for r in b], device=dev)[:, None]
            f0c = torch.stack([(pz * sd + mean - LF0_MU) / LF0_SD, vu * 2 - 1], -1).masked_fill(fpad[..., None], 0)
            M._extra = T6.extras(b, dev)
            M._qual = qual_batch(QU, b, dev, drop=0.0)
            with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
                if hasattr(M, "artic"):
                    from soma_flow.articulatory import features as _AR
                    M._artic_frames = _AR.batch(b, x.shape[1], dev, p_noframe=1.0, p_none=0.15)   # 합성: 상수만(물리·artic 모드) 또는 없음(기본 soma 모드)
                mu, hh, g, kind, inp = teacher7(M, ids, pos, x, pz, vu, nx, ny, fpad, bv, emo, inten, style,
                                                states=states_batch(UN, b, x.shape[1], dev) if UN else None)
            M._extra = M._qual = None
            mu, hh, g, inp = mu.float(), hh.float(), g.float(), inp.float()
            # 파형 정답
            wavs = [np.load(pidx[r["id"]])["wav"].astype(np.float32) / 32767 for r in b]
            segs, wsegs = [], []
            for i, (r, w) in enumerate(zip(b, wavs)):
                L = min(int(ny[i]), len(w) // 512)
                s0 = rnd.randrange(0, max(1, L - SEG_F))
                segs.append(s0); wsegs.append(torch.from_numpy(w[s0 * 512:(s0 + SEG_F) * 512].copy()))
            y = torch.stack([torch.nn.functional.pad(t, (0, SEG_F * 512 - len(t))) for t in wsegs]).to(dev)[:, None]
            # 멜 그리기: 앞 단계는 기울기 없이, 마지막 단계만 기울기
            with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
                with torch.no_grad():
                    xs = torch.randn_like(mu) * 0.667
                    ts = torch.linspace(0, 1, a.nfe + 1, device=dev)
                    for i in range(a.nfe - 1):
                        xs = xs + (ts[i + 1] - ts[i]) * P.mel(xs, ts[i].expand(mu.shape[0]), mu, hh, g, fpad, kind, inp, f0c)
                v = P.mel(xs, ts[-2].expand(mu.shape[0]), mu, hh, g, fpad, kind, inp, f0c)
                xh = (xs + (ts[-1] - ts[-2]) * v).float()
                l_fm = P.mel.loss(x.float(), mu, hh, g, fpad, kind, inp, f0c)        # 제자리 지키기
            mel = GradScale.apply(xh, a.flow_w) * mnorm[1] + mnorm[0]
            mseg = torch.stack([mel[i, s0:s0 + SEG_F] for i, s0 in enumerate(segs)]).transpose(1, 2)
            yh = G(mseg)
            od.zero_grad(set_to_none=True)
            r1, g1, _, _ = mpd(y, yh.detach()); r2, g2, _, _ = mrd(y, yh.detach())
            ld = discriminator_loss(r1, g1)[0] + discriminator_loss(r2, g2)[0]
            ld.backward(); torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), h.clip_grad_norm); od.step()
            og.zero_grad(set_to_none=True)
            lm = melloss(y, yh) * h.lambda_melloss
            r1, g1, f1r, f1g = mpd(y, yh); r2, g2, f2r, f2g = mrd(y, yh)
            lg = lm + generator_loss(g1)[0] + generator_loss(g2)[0] + feature_loss(f1r, f1g) + feature_loss(f2r, f2g)
            tot = lg + l_fm
            if not torch.isfinite(tot):
                continue
            tot.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), h.clip_grad_norm)
            torch.nn.utils.clip_grad_norm_(P.mel.parameters(), 1.0)
            og.step(); step += 1
            for k, vv in (("mel", lm.item() / h.lambda_melloss), ("g", lg.item()), ("d", ld.item()), ("fm", l_fm.item())):
                acc[k] = acc.get(k, 0) + vv
        except torch.cuda.OutOfMemoryError:
            oom_skip += 1
            M._extra = M._qual = M._artic_frames = None
            if S is not None:
                S._art = None
            od.zero_grad(set_to_none=True); og.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"[VRAM 상한 보호] step={step} 배치 건너뜀 (누적 {oom_skip}회)", flush=True)
            continue
        if step % 100 == 0:
            if _vram_hi and torch.cuda.memory_reserved(dev) > _vram_hi:
                torch.cuda.empty_cache()                            # 단편화된 예약 캐시 해제 → WDDM 스왑 방지
            rec = {k: round(vv / 100, 4) for k, vv in acc.items()}; acc = {}
            rec.update(step=step, sps=round(100 / (time.time() - t0), 2), t=time.strftime("%H:%M:%S"))
            if oom_skip:
                rec["oom_skip"] = oom_skip
            t0 = time.time(); logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
        if step % 2000 == 0:
            save()
            try:
                evaluate()
            except Exception as e:
                print("[점검 실패]", repr(e), flush=True)
                P.train(); G.train()
    save()
    print("완료", flush=True)


if __name__ == "__main__":
    main()
