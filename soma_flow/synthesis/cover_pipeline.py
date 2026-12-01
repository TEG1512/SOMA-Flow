"""소마 노래 커버 — RVC Cover Studio 파이프라인을 그대로 따른다(음색 변환 모델만 소마 SingVC).
RVC Cover Studio(app/engine.py Engine)의 메서드와 workers/*.py 를 직접 불러 쓴다 → 문턱·순서·후처리가 같다.

  1) 입력을 44.1kHz 스테레오로(ffmpeg) → 고품질 분리(clean_sep_worker: Roformer → Karaoke → 잔향 절반 제거)
  2) 곡 분석(analyze_worker song: RMVPE 음역·잔향·치찰음·잡음·조성) → Engine.auto_settings 로 키·잔향 제거 여부·잡음 정리 결정
     키는 Engine._fit_shift 로 '소마 노래 학습 음역 프로필'(soma_profile)에 맞춤. 옥타브만(기본) / 반음 단위 + 반주 이동(--fit semitone)
  3) 메인 보컬 되찾기·코러스 처리(소마 전용 개선, --backing keep 이면 RVC 와 같게 원곡 코러스를 반주에 둠)
  4) 음높이 다듬기(humanize_worker: 비브라토·스쿱·드리프트, WORLD)
  5) 여러 테이크 변환(기본 4: rmvpe · harvest · rmvpe 온도↑ · rmvpe 다른 시드) — 보컬 전체를 끊김 없이(겹치는 긴 창 + 교차 페이드)
     → best_of_worker(0.5초 구간별 최선 테이크 + 0.1초 가래 소리 교체 + 노이즈 게이트 -50dB)
  6) 잡음 정리(바닥 잡음 > -40dB 일 때, Applio 와 같은 noisereduce) · 음정 보정(pitchfix_worker, Praat PSOLA)
  7) 자동 음량(analyze_worker gain) · 키를 옮겼으면 반주는 ffmpeg asetrate(재생 속도) 방식
  8) 자동 믹싱(automix_worker: 고역 복원·EQ·디에서·컴프·원곡 리버브·숨소리·더블링·포화·밝기 보정·사이드체인·-14 LUFS)
     실패하면 Engine.mix(ffmpeg amix + 리미터)
  9) (선택) 가사 자막·영상·썸네일(Engine.make_lyrics / make_video / make_thumbnail)
결과: soma_cover.mp3(완성본) · soma_cover.wav · soma_vocal.wav · settings.json (+ soma_cover.mp4, _thumb.jpg)"""
import glob
import os
from soma_flow.paths import REPO_ROOT, SING_CKPT_DIR, COVERS_DIR, SOMA_DATA_ROOT, SOMA_EXT_ROOT
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch
import os

VL = REPO_ROOT
sys.path.insert(0, VL)
RVC_APP = os.path.join(SOMA_EXT_ROOT, r"RVC-CoverStudio\app")
SR = 44100
CK = SING_CKPT_DIR
PROFILE = os.path.join(CK, "soma_sing_profile.json")
BREATHS = os.path.join(CK, "soma_breaths")
TAKES = [("rmvpe", 0.30, 1), ("harvest", 0.30, 1), ("rmvpe", 0.45, 2), ("rmvpe", 0.30, 3)]


def engine(log=print):
    import importlib.util
    if RVC_APP in sys.path:
        sys.path.remove(RVC_APP)
    sys.path.insert(0, RVC_APP)                           # engine.py 가 'import video' 를 쓴다
    E = sys.modules.get("rvc_cs_engine")
    if E is None:                                         # voicelab 에도 engine 이름이 있어 파일 경로로 불러옴
        spec = importlib.util.spec_from_file_location("rvc_cs_engine", os.path.join(RVC_APP, "engine.py"))
        E = importlib.util.module_from_spec(spec); sys.modules["rvc_cs_engine"] = E; spec.loader.exec_module(E)
    return E, E.Engine(E.load_cfg(), log=lambda s: print(s, flush=True))


def soma_profile():
    """소마 노래 모델의 여성/소마 음역 프로필(analyze_worker model 모드와 같은 항목: median·p05~p95·hist). 한 번 만들어 둔다."""
    if os.path.exists(PROFILE):
        cached = json.load(open(PROFILE, encoding="utf-8"))
        if cached.get("v") == 2:
            return cached
    from soma_flow.training.singing_data import clean_rows
    from soma_flow.models.unified_flow import SING_DIR
    bv = json.load(open(os.path.join(SING_DIR, "body_vectors.json"), encoding="utf-8"))
    fem = {k for k, v in bv.items() if np.exp(v[-2]) >= 220.0}      # 남성 저음 화자 제외(소마 기준 ~340Hz)
    rows = clean_rows([json.loads(l) for l in open(os.path.join(SING_DIR, "manifest.jsonl"), encoding="utf-8")])
    speech = ("vctk", "speech_ko", "speech_zh", "speech_ja", "aug_hi")
    rows = [r for r in rows if r["src"] not in speech and r.get("spk") in fem]
    try:
        from soma_flow.data.singing_f0_fix import override
    except Exception:
        override = lambda p: None
    rng = np.random.default_rng(0)
    vals = []
    for i in rng.choice(len(rows), min(1500, len(rows)), replace=False):
        r = rows[int(i)]
        f = override(r["path"])
        if f is None:
            try:
                f = np.load(r["path"])["f0"].astype(np.float32)
            except Exception:
                continue
        vals.append(f[f > 50])
    v = np.concatenate(vals)
    midi = np.round(69 + 12 * np.log2(v / 440.0)).astype(int)
    u, c = np.unique(midi, return_counts=True)
    prof = dict(v=2, median=float(np.median(v)), **{f"p{p:02d}": float(np.percentile(v, p)) for p in (5, 10, 25, 75, 90, 95)},
                hist={int(a): round(float(b) / len(v), 5) for a, b in zip(u, c)}, source="sing_manifest_female", n_frames=int(len(v)))
    os.makedirs(CK, exist_ok=True)
    json.dump(prof, open(PROFILE, "w", encoding="utf-8"), indent=1)
    return prof


def breath_dir(eng, covers_dir):
    """숨소리 모음(breath_bank_worker). RVC 는 모델 학습 보컬에서 만든다 → 소마는 지금까지 만든 소마 커버 보컬에서 만든다."""
    if os.path.isdir(BREATHS) and glob.glob(os.path.join(BREATHS, "*.wav")):
        return BREATHS
    src = sorted(glob.glob(os.path.join(covers_dir, "*", "soma_vocal.wav")), key=os.path.getmtime)[-12:]
    if src:
        try:
            n = eng.build_breath_bank(dict(dir=CK), src)            # → CK/breaths
            os.makedirs(BREATHS, exist_ok=True)
            for f in glob.glob(os.path.join(CK, "breaths", "*.wav")):
                shutil.move(f, os.path.join(BREATHS, os.path.basename(f)))
            print(f"   숨소리 모음 {n}개 만듦 ← 소마 커버 {len(src)}곡", flush=True)
        except Exception as e:
            print(f"   숨소리 모음 실패(숨소리 없이 진행): {e}", flush=True)
    return BREATHS if glob.glob(os.path.join(BREATHS, "*.wav")) else ""


def rd(p):
    import torchaudio
    y, sr = sf.read(p, dtype="float32", always_2d=True)
    y = y.mean(1)
    return y if sr == SR else torchaudio.functional.resample(torch.from_numpy(y), sr, SR).numpy()


class Converter:
    """소마 SingVC 로 트랙 전체를 끊김 없이 변환: 12초 창, 1.5초 겹침, 겹친 곳은 교차 페이드(구절로 자르지 않음)."""

    def __init__(self, a, dev, rb):
        import soma_flow.training.singing_data as T
        from soma_flow.models.singing import SingVC
        self.T, self.a, self.dev, self.rb = T, a, dev, rb
        s, _ = T.load_norms()
        self.mnorm = tuple(t.to(dev) for t in s["mnorm"]); self.bnorm = tuple(t.to(dev) for t in s["bnorm"])
        from soma_flow.models.singing import resolve
        self.model, voc_gen = resolve(a.ckpt, dev, T.CK); self.model.eval()
        print(f"   노래 모델 {a.ckpt} · 보코더 세대 {voc_gen}", flush=True)
        T.BODY_CFG = getattr(a, "body_cfg", 1.0)
        if self.model.null is not None:
            print(f"   몸 CFG x{T.BODY_CFG:g} (블록별 몸 변조 {'있음' if self.model.bmod is not None else '없음'})", flush=True)
        from soma_flow.synthesis.cover import _artic_arg                # V8 노래 입구 발성 기관 상수(--artic / --artic-delta)
        self.art = _artic_arg(a) if hasattr(a, "artic") else None
        if self.art is not None and getattr(self.model, "art", None) is None:
            print("   [주의] 이 노래 모델에는 발성 기관 입구가 없어 --artic 을 무시합니다", flush=True); self.art = None
        print(f"   발성 기관 상수(z): {'입력 없음' if self.art is None else [round(float(v), 3) for v in self.art]}", flush=True)
        from soma_flow.synthesis.viz import V as _V
        _V.attach(self.model)
        self.body = {"x": np.asarray(rb, np.float32).tolist()}
        import soma_flow.models.vocoder as V
        os.environ["LUNA_GEN"] = voc_gen; V._m.clear()
        self.V = V

    def track(self, trk, key, method, temp, seed, tmpdir, win=12.0, ov=1.5, floor=.005):
        import torchaudio
        from soma_flow.models import singing_content as C
        from soma_flow.synthesis.cover import blur_content, follow_loudness
        from soma_flow.synthesis.pitch_rmvpe import f0_mel
        from soma_flow.models.vocoder import mel as to_mel
        T, dev = self.T, self.dev
        W, O = int(win * SR), int(ov * SR)
        hop = W - O
        n = len(trk)
        out = np.zeros(n, np.float32); wsum = np.zeros(n, np.float32)
        os.makedirs(tmpdir, exist_ok=True)
        starts = list(range(0, max(1, n - O), hop))
        for j, s0 in enumerate(starts):
            s1 = min(n, s0 + W)
            seg = trk[s0:s1].astype(np.float32)
            pk = float(np.abs(seg).max())
            fade = np.ones(s1 - s0, np.float32)
            if j > 0:
                k = min(O, s1 - s0); fade[:k] = np.linspace(0, 1, k)
            if s1 < n:
                k = min(O, s1 - s0); fade[-k:] = np.minimum(fade[-k:], np.linspace(1, 0, k))
            wsum[s0:s1] += fade
            if pk < floor or s1 - s0 < 2048:
                continue
            sn = seg / pk * .9
            s16 = torchaudio.functional.resample(torch.from_numpy(sn), SR, 16000).numpy()
            with torch.inference_mode():
                m = to_mel(torch.from_numpy(sn).to(dev)[None])[0].T.cpu().numpy()
            f, _ = f0_mel(s16, len(m), dev=str(dev), method=method)
            if (f > 1).mean() < .01:
                continue
            cont = blur_content(C, s16, dev, self.a.blur, self.a.cshift)
            p = os.path.join(tmpdir, f"w{j:04d}.npz")
            np.savez(p, mel=m.astype(np.float16), f0=f.astype(np.float16), cont=C.project(cont, C.PCA_PATH))
            torch.manual_seed(seed * 1000 + j)
            it = T.item(dict(path=p, spk="x", band=128), self.body, self.bnorm, crop=0)
            from soma_flow.synthesis.viz import V as _V
            _V.begin(j=j, nwin=len(starts), t0=round(s0 / SR, 2), t1=round(s1 / SR, 2), method=method, temp=temp)
            mm = T.convert(self.model, it, self.mnorm, self.bnorm, self.rb, key, dev, steps=self.a.steps, temp=temp, art=self.art)
            _V.end(mel_in=m, mel_out=mm, f0=f, key=key, cont=cont)
            w = self.V.vocode(mm, dev).astype(np.float32)
            L = min(len(w), s1 - s0)
            w = follow_loudness(w[:L], seg[:L])
            out[s0:s0 + L] += w * fade[:L]
        return out / np.maximum(wsum, 1e-3) * (wsum > 0)


def denoise(eng, path, strength):
    """Applio --clean_audio 와 같은 noisereduce(정상 잡음 아님, prop_decrease=strength). Applio 환경 파이썬에서 실행."""
    code = ("import sys,soundfile as sf,noisereduce as nr;y,sr=sf.read(sys.argv[1]);"
            "z=nr.reduce_noise(y=y,sr=sr,stationary=False,prop_decrease=float(sys.argv[2]));sf.write(sys.argv[1],z,sr)")
    eng.run([eng.cfg["uvr_python"], "-c", code, path, f"{strength:.2f}"])


def run(a):
    import soma_flow.synthesis.cover as CV
    from soma_flow.synthesis.infer import soma_body_raw
    E, eng = engine()
    name = os.path.splitext(os.path.basename(a.song))[0]
    out = a.out or os.path.join(COVERS_DIR, name)
    os.makedirs(out, exist_ok=True)
    dev = torch.device(a.dev)
    sd = os.path.join(out, "stems_hq")
    ext = os.path.splitext(a.song)[1]
    src = os.path.join(out, "source" + ext)
    if os.path.abspath(a.song) != os.path.abspath(src) and not os.path.exists(src):
        shutil.copy(a.song, src)

    # 1) 분리 — Engine.separate_hq 와 같은 순서(44.1kHz 스테레오로 바꾼 뒤 clean_sep_worker)
    print("1) 보컬 분리 (MelBand Roformer → Karaoke → 잔향 절반 제거)", flush=True)
    need = [os.path.join(sd, f) for f in ("inst.wav", "vocals.wav", "vocals_dry.wav")]
    if not all(os.path.exists(p) for p in need):
        os.makedirs(sd, exist_ok=True)
        wav = os.path.join(sd, "_in.wav")
        eng._ff(["-i", src, "-ac", "2", "-ar", "44100", wav])
        eng.run([eng.cfg["sep_python"], os.path.join(E.res_dir(), "workers", "clean_sep_worker.py"), wav, sd, eng.cfg["sep_models"], "0.5"])
        try:
            os.remove(wav)
        except OSError:
            pass
    else:
        print("   분리 결과가 이미 있어 재사용", flush=True)
    st_p = {k: os.path.join(sd, f) for k, f in (("vocals", "vocals.wav"), ("dry", "vocals_dry.wav"), ("lead", "lead.wav"),
                                                 ("backing", "backing.wav"), ("inst", "inst.wav"), ("inst_only", "inst_only.wav"))}

    # 2) 곡 분석 + 자동 설정
    song = eng.analyze_song(st_p["vocals"], st_p["dry"])
    brief = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in song.items() if k != "hist"}
    print("   곡 분석: " + json.dumps(brief, ensure_ascii=False), flush=True)
    prof = soma_profile()
    st = E.Engine.auto_settings(song, prof, a.fit == "semitone")
    for w in st["why"]:
        if any(x in w for x in ("인덱스", "protect", "포먼트")):
            continue
        if a.fit == "none" and ("피치 " in w or "음역 " in w):
            continue
        print("   [자동] " + w, flush=True)
    print("   [자동] (RVC 전용 항목 인덱스·protect·포먼트는 소마 모델에 해당 없음 → 소마는 몸 벡터로 음색을 정함)", flush=True)
    if st.get("f0_method") == "fcpe":
        print("   [자동] 초고음 fcpe → 소마는 RMVPE(+옥타브 보정)로 대신", flush=True)
    if not a.auto_dereverb:
        st["dereverb"] = True
    if a.fit == "none":
        key = float(a.key)
        inst_shift = float(a.key)
        st["pitch"] = int(round(key))
        print(f"   [키 설정] 자동 키 변경 끔 → 입력한 키 {key:+.0f}반음 그대로 유지 (반주 이동 {inst_shift:+.0f}반음)", flush=True)
    else:
        key = float(st["pitch"]) + a.key
        inst_shift = key if a.fit == "semitone" else (float(a.key) if a.key else 0.0)

    # 3) 변환 입력: 잔향 제거본(dereverb) 또는 코러스만 뺀 원 보컬(lead). + 메인 되찾기 · 코러스
    voc = rd(st_p["dry"] if st["dereverb"] or not os.path.exists(st_p["lead"]) else st_p["lead"])
    print(f"   변환 입력: {'잔향 제거 보컬' if st['dereverb'] else '원 보컬(잔향 유지, 원곡이 충분히 건조)'}", flush=True)
    acc = rd(st_p["inst"]); bk = None
    if os.path.exists(st_p["backing"]) and a.backing != "keep":
        bk = rd(st_p["backing"]); acc = rd(st_p["inst_only"])
    if a.repair and os.path.exists(st_p["backing"]):
        voc, bk_fix, rep = CV.repair_lead(sd, voc)
        if bk is not None:
            bk = bk_fix
        else:
            io_ = rd(st_p["inst_only"]); L_ = min(len(io_), len(bk_fix)); acc = io_[:L_] + bk_fix[:L_]
        print(f"   메인 보컬 되찾기: {rep['n']}곳 · {rep['sec']:.1f}초 {rep['spans'][:8]}", flush=True)
    print(f"   코러스: {dict(soma='소마 목소리로 바꿔 섞음', drop='뺌', keep='원곡 그대로(RVC 와 같음)')[a.backing]}", flush=True)
    vin = os.path.join(out, "_lead_in.wav"); sf.write(vin, voc, SR)

    # 4) 음높이 다듬기
    for f in glob.glob(os.path.join(out, "_lead_in_human*.wav")):       # Engine.humanize 는 파일 이름으로 재사용 → 지난 실행 것 지움
        os.remove(f)
    if a.humanize > 0:
        vin = eng.humanize(vin, a.humanize)
    vin_y = rd(vin)

    # 5) 여러 테이크 → 구간별 최선
    if getattr(a, "body_json", ""):
        rb = np.asarray(json.load(open(a.body_json, encoding="utf-8")), np.float32)
        if rb.shape != (258,):
            raise ValueError(f"--body-json 은 258차원 배열이어야 합니다(받은 {rb.shape})")
        print(f"   목소리: 258차원 몸 벡터 원값 직접 사용 (f0={float(np.exp(rb[256])):.1f}Hz, sd={float(rb[257]):.3f})", flush=True)
    else:
        rb = soma_body_raw("cpu")
        if a.cute != 1.0 or a.body_mix:
            rb = CV.cute_body(rb, a.cute, a.body_mix)
            print(f"   목소리: 공명 x{a.cute:g}" + (f" · 섞은 가수 {a.body_mix}" if a.body_mix else ""), flush=True)
    cv = Converter(a, dev, rb)
    n = max(1, a.takes)
    takes = []
    for k, (meth, temp, seed) in enumerate(TAKES[:n]):
        print(f"STEP 소마 변환 {k + 1}/{n} (음높이 {meth}, 온도 {temp}, 시드 {seed}, 키 {key:+.0f})", flush=True)
        from soma_flow.synthesis.viz import V as _V
        _V.ctx = dict(take=k + 1, ntake=n, track="lead")
        _V.emit(type="take", take=k + 1, ntake=n, method=meth, temp=temp, seed=seed, key=key, dur=round(len(vin_y) / SR, 1))
        y = cv.track(vin_y, key, meth, temp, seed, os.path.join(out, "_tmp", f"t{k}"))
        p = os.path.join(out, f"_take{k + 1}_{meth}.wav"); sf.write(p, y, SR); takes.append(p)
    ow = os.path.join(out, "soma_vocal.wav")
    if n > 1 or eng.cfg.get("gate_db") not in (None, "", "off"):
        print("STEP 구간별 최선 테이크 선택 + 노이즈 게이트", flush=True)
        r = eng.best_of(vin, takes, ow)
        from soma_flow.synthesis.viz import V as _V
        _V.emit(type="best", choice=r.get("choice"), bad=r.get("bad", 0))
        print(f"   선택 비율 {r.get('choice')} · 모든 테이크가 어긋난 0.5초 구간 {r.get('bad', 0)}개 · 가래 교체 {r.get('gurgle_swapped')}", flush=True)
    else:
        shutil.copy(takes[0], ow)
    back = None
    if bk is not None and a.backing == "soma":
        print("STEP 소마 코러스 변환", flush=True)
        from soma_flow.synthesis.viz import V as _V
        _V.ctx = dict(take=0, ntake=n, track="backing")
        back = cv.track(bk, key, "rmvpe", 0.30, 1, os.path.join(out, "_tmp", "bk"), floor=max(.005, .03 * float(np.abs(voc).max())))
        sf.write(os.path.join(out, "soma_backing.wav"), back, SR)
    del cv; torch.cuda.empty_cache()

    # 6) 잡음 정리 · 음정 보정
    if st.get("clean_audio"):
        print(f"STEP 잡음 정리 (바닥 잡음 {song.get('noise_db', 0):.0f}dB → 세기 {st['clean_strength']})", flush=True)
        try:
            denoise(eng, ow, st["clean_strength"])
        except Exception as e:
            print(f"   잡음 정리 건너뜀: {e}", flush=True)
    if a.pitchfix > 0:
        try:
            eng.pitchfix(vin, ow, key, a.pitchfix)
        except Exception as e:
            print(f"   음정 보정 건너뜀: {e}", flush=True)

    # 7) 반주(키 이동은 ffmpeg asetrate — Engine.full_cover 와 같은 식) + 소마 코러스
    gain = eng.auto_gain(st_p["vocals"], ow) if a.auto_gain else 0.0
    print(f"   [자동] 보컬 음량 {gain:+.1f}dB (원곡 보컬/반주 밸런스 유지)", flush=True)
    im = os.path.join(out, "_inst_mix.wav"); sf.write(im, acc, SR)
    if inst_shift:
        rr = 2 ** (inst_shift / 12); im2 = os.path.join(out, "_inst_shift.wav")
        eng._ff(["-i", im, "-af", f"asetrate={44100 * rr:.0f},aresample=44100,atempo={1 / rr:.6f}", im2]); im = im2
    if back is not None:
        ia = rd(im); L_ = min(len(ia), len(back)); ia = ia.copy(); ia[:L_] += back[:L_]
        im = os.path.join(out, "_inst_mix2.wav"); sf.write(im, ia, SR)

    # 8) 자동 믹싱
    mp3 = os.path.join(out, "soma_cover.mp3")
    done = False
    if a.automix > 0:
        try:
            eng.automix(ow, st_p["lead"] if os.path.exists(st_p["lead"]) else st_p["vocals"], st_p["dry"], im, mp3, a.automix,
                        a.human_feel, breath_dir(eng, COVERS_DIR) if a.human_feel > 0 else "")
            done = True
        except Exception as ex:
            print(f"   ⚠ 자동 믹싱 실패, 기본 믹스로 진행: {str(ex)[:300]}", flush=True)
    if not done:
        eng.mix(ow, im, mp3, gain, 0)
    eng._ff(["-i", mp3, "-ar", "44100", os.path.join(out, "soma_cover.wav")])

    # 9) 가사 자막 · 영상 · 썸네일
    title = a.title or name
    if a.video:
        style = eng.style(None)
        lyr = ""
        if a.lyrics:
            try:
                lyr = eng.make_lyrics(st_p["dry"], os.path.join(out, "lyrics.json"), "auto", title, song.get("duration"), "auto")
            except Exception as ex:
                print(f"   가사 자막 실패, 자막 없이 진행: {ex}", flush=True)
        sub = style["sub_template"].format(model="소마", title=title)
        eng.make_video(mp3, os.path.join(out, "soma_cover.mp4"), title, sub, a.image or "", None, lyr, style)
        try:
            eng.make_thumbnail(os.path.join(out, "soma_cover_thumb.jpg"), title, sub, a.image or "", style)
        except Exception as ex:
            print(f"   썸네일 실패: {ex}", flush=True)
    json.dump(dict(settings={k: v for k, v in st.items()}, key=key, inst_shift=inst_shift, song=brief, takes=n,
                   humanize=a.humanize, pitchfix=a.pitchfix, automix=a.automix, human_feel=a.human_feel, backing=a.backing,
                   cute=a.cute, body_mix=a.body_mix, ckpt=a.ckpt),
              open(os.path.join(out, "settings.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for f in glob.glob(os.path.join(out, "_take*.wav")) + glob.glob(os.path.join(out, "_inst_*.wav")) + glob.glob(os.path.join(out, "_lead_in*.wav")):
        try:
            os.remove(f)
        except OSError:
            pass
    shutil.rmtree(os.path.join(out, "_tmp"), ignore_errors=True)
    print("끝:", out, flush=True)
