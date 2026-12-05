"""VoiceLab Studio 노래 커버 탭: 로컬 오디오 파일 → soma_flow.synthesis.cover 로 소마 커버.
한 번에 하나씩(GPU 보호). 작업마다 기록을 남기고, 결과는 COVERS_DIR/<id>_<설정> 에 저장."""
import json
import os
from soma_flow.paths import REPO_ROOT, CKPT_DIR, SING_CKPT_DIR, COVERS_DIR
import os
import re
import subprocess
import sys
import threading
import time

ROOT = REPO_ROOT
PY = sys.executable
COVERS = COVERS_DIR
DL = os.path.join(COVERS_DIR, '_downloads')
CK = SING_CKPT_DIR
OUTS = ('soma_cover.mp3', 'soma_cover.wav', 'soma_vocal.wav', 'soma_cover.mp4', 'soma_cover_thumb.jpg', 'vocals.wav', 'accomp.wav')
MIME = {'.mp3': 'audio/mpeg', '.wav': 'audio/wav', '.mp4': 'video/mp4', '.jpg': 'image/jpeg'}

# 목소리 프리셋: (공명 배율, 섞을 가수, 폴더 이름표, 기준 몸). 기본 = center(학습 데이터 평균 몸 벡터, z=0)
VOICES = {"center": (1.0, "", "center", "center"), "soma": (1.0, "", "soma", "soma"),
          "cute1.06": (1.06, "", "cute1.06", "soma"), "cute1.12": (1.12, "", "cute1.12", "soma")}

_LOCK = threading.Lock()
JOB = dict(state='idle')              # idle | download | cover | done | error | stopped
_PROC = {'p': None}


_UNI = {}


def unified_gens():
    """노래 입구가 든 통합 모델 세대(tts2/ckpt/flow2_latest_<세대>.pt, 이름 꼬리 _from6a 등 보관본 제외)"""
    import torch
    d = CKPT_DIR; out = []
    for f in sorted(os.listdir(d)):
        m = re.fullmatch(r'flow2_latest_(v\d+[a-z]?)\.pt', f)
        if not m:
            continue
        p = os.path.join(d, f); key = (p, os.path.getmtime(p))
        if key not in _UNI:
            try:
                _UNI[key] = 'S' in torch.load(p, map_location='cpu', weights_only=False, mmap=True)
            except Exception:
                _UNI[key] = False
        if _UNI[key]:
            out.append('gen:' + m.group(1))
    return out


def ckpts():
    """통합 모델 세대(gen:v6b …) 먼저, 그다음 예전 단독 노래 모델 파일(사본 singvc_<통합 세대> 는 숨김)"""
    gens = unified_gens()
    try:
        fs = sorted(f for f in os.listdir(CK) if f.startswith('singvc') and f.endswith('.pt')
                    and not any(f == f'singvc_{g[4:]}_latest.pt' for g in gens))
    except OSError:
        fs = []
    return gens + fs or ['singvc_v6c_latest.pt']


def pick_dev():
    """남은 메모리가 가장 많은 GPU"""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10).stdout
        best = max((int(f), int(i)) for i, f in (l.split(',') for l in out.strip().splitlines()))
        return f'cuda:{best[1]}'
    except Exception:
        return 'cuda:0'


def vid_of(url):
    m = re.search(r'(?:v=|youtu\.be/|shorts/|embed/)([\w-]{11})', url)
    return m.group(1) if m else re.sub(r'[^\w-]', '_', url)[-40:]


def _log(s):
    JOB.setdefault('log', []).append(time.strftime('[%H:%M:%S] ') + s)
    JOB['log'] = JOB['log'][-400:]


def _run(cmd, stage, extra=None):
    JOB['state'] = stage
    _log('$ ' + ' '.join(cmd))
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', **(extra or {}))
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace',
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    _PROC['p'] = p
    for line in p.stdout:
        line = line.rstrip()
        if line and not re.search(r'FutureWarning|UserWarning|WeightNorm\.apply|torchao|Redirects are|return t\.to\(', line):
            _log(line)
    p.wait()
    _PROC['p'] = None
    return p.returncode


AUDIO_EXTS = ('.wav', '.flac', '.mp3', '.m4a', '.ogg', '.opus', '.webm', '.aac')


def _audio_files(d):
    return [f for f in os.listdir(d) if f.startswith('song.') and f.lower().endswith(AUDIO_EXTS)]


ART_NAMES = ['성도 길이', 'H1-H2(성대 긴장)', '목소리 밝기', '숨 섞임', '비강']


def _artic_args(o, out):
    """발성 기관 상수(V8 노래 입구) → soma_flow.synthesis.cover 의 --artic 인자.
    artic_mode: none(입력 없음) · center(평균 기준점 0σ, 기본) · soma(예전 소마 기준점) · manual(평균 0σ + delta 5개, z)
                · phys(발성 기관 엔진 탭 설정 → 평균 기준 보정 변환, 말하기 phys 모드와 같은 계산)"""
    import numpy as np
    mode = str(o.get('artic_mode') or 'center')
    if mode == 'none':
        return ['--artic', 'none']
    if mode == 'phys':
        from soma_flow.articulatory.physics_bridge import phys_const
        c, info = phys_const(o.get('phys_cfg') or {}, float(o.get('phys_strength', 1.0)), baseline='center')
        if c is None:
            raise RuntimeError('발성 기관 통계(stats.json)가 없어 물리 엔진 설정을 변환할 수 없습니다')
        _log(f"발성 기관 엔진 설정 → 상수 {np.round(c, 3).tolist()} (성도 {info.get('tract_cm')}cm)")
    elif mode == 'soma':
        from soma_flow.articulatory.physics_bridge import soma_anchor
        anc = soma_anchor()
        c = np.zeros(5, np.float32) if anc is None else np.asarray(anc, np.float32)
    else:
        c = np.zeros(5, np.float32)
        if mode == 'manual':
            d = np.asarray(o.get('artic_delta') or [0] * 5, np.float32)
            if d.shape != (5,):
                raise RuntimeError('발성 기관 조절값은 5개여야 합니다')
            c = c + d
    c = np.clip(np.asarray(c, np.float32), -4, 4)
    json.dump(dict(mode=mode, const=[round(float(x), 4) for x in c], names=ART_NAMES),
              open(os.path.join(out, 'artic.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    _log('발성 기관 상수: ' + ', '.join(f'{n} {x:+.2f}' for n, x in zip(ART_NAMES, c)))
    return ['--artic', json.dumps([round(float(x), 4) for x in c])]


def _work(o):
    try:
        src = o['src'].strip().strip('"')
        if not os.path.exists(src):
            raise RuntimeError(f'로컬 오디오 파일을 찾을 수 없습니다: {src}')
        song, vid = src, re.sub(r'[^\w-]', '_', os.path.splitext(os.path.basename(src))[0])
        dev = o.get('dev') or 'auto'
        if dev == 'auto':
            dev = pick_dev()
        key = float(o.get('key') or 0)
        fit = o.get('fit') or 'none'
        ck = o.get('ckpt') or 'gen:v8'
        vname = str(o.get("voice") or "center")
        vp = VOICES.get(vname, VOICES["center"])
        cks = re.sub(r'[^0-9A-Za-z_.+-]', '', ck.replace('gen:', '').replace('singvc', '').replace('_latest.pt', '').strip('_')) or 'x'
        vtag = "_raw258" if vname == "raw" else "_" + vp[2]
        tag = f"{cks}_k{key:+g}_{fit}" + ("" if (o.get("backing") or "soma") == "soma" else "_bk" + o.get("backing")) + vtag
        am = str(o.get('artic_mode') or 'center')
        if am != 'none':
            import hashlib
            sig = json.dumps([am, o.get('artic_delta'), o.get('phys_cfg'), o.get('phys_strength')], sort_keys=True, default=str)
            tag += f"_art{am}" + ("" if am in ("soma", "center") else hashlib.md5(sig.encode()).hexdigest()[:6])
        out =os.path.join(COVERS, f'yt_{vid}_{tag}')
        JOB.update(out=out, name=os.path.basename(out), dev=dev)
        os.makedirs(out, exist_ok=True)
        bjson = ""
        if vname == "raw":
            import numpy as np
            bv = np.asarray(o.get("body_vec") or [], np.float32)
            if bv.shape != (258,):
                raise RuntimeError(f"258차원 몸 벡터 원값이 비어 있거나 개수가 맞지 않습니다({bv.size}개). 신경망 목소리 탭 → 원값(258차원)에서 설정하거나 아래 칸에 붙여 넣어 주세요.")
            bjson = os.path.join(out, "body_vec_258.json")
            json.dump([round(float(x), 6) for x in bv], open(bjson, "w", encoding="utf-8"))
        art_args = _artic_args(o, out)
        vz = os.path.join(out, 'viz.jsonl')
        if os.path.exists(vz):
            os.remove(vz)
        JOB['viz'] = vz
        cmd = [PY, '-u', '-m', 'soma_flow.synthesis.cover', song, '--ckpt', ck, '--dev', dev, '--key', str(key), '--fit', fit,
               '--sep', o.get('sep') or 'hq', '--backing', o.get('backing') or 'soma',
               '--body-base', vp[3], '--cute', str(vp[0]), '--body-mix', vp[1], '--out', out,
               '--takes', str(int(o.get('takes', 4))), '--humanize', str(float(o.get('humanize', 0))),
               '--pitchfix', str(float(o.get('pitchfix', 0))), '--automix', str(float(o.get('automix', 1))),
               '--human-feel', str(float(o.get('human_feel', 1))), '--video', '1' if o.get('video') else '0',
               '--title', JOB.get('title', ''), '--image', JOB.get('image', '')]
        if bjson:
            cmd += ['--body-json', bjson]
        cmd += art_args
        rc = _run(cmd, 'cover', {'LUNA_VIZ': vz})
        if JOB['state'] == 'stopped':
            return
        if rc != 0 or not os.path.exists(os.path.join(out, 'soma_cover.wav')):
            raise RuntimeError(f'커버 실패 (코드 {rc}) — 위 기록 확인')
        JOB['files'] = [f for f in OUTS if os.path.exists(os.path.join(out, f))]
        JOB['state'] = 'done'
        _log(f'완료: {out}')
    except Exception as e:
        JOB['state'] = 'error'; JOB['error'] = str(e); _log('[오류] ' + str(e))
    finally:
        JOB['t1'] = time.time()


def start(o):
    with _LOCK:
        if JOB.get('state') in ('download', 'cover'):
            raise RuntimeError('이미 커버를 만드는 중이에요')
        if not (o.get('src') or '').strip():
            raise RuntimeError('유튜브 URL 이나 파일 경로를 넣어 주세요')
        JOB.clear(); JOB.update(state='download', src=o['src'], opt=o, t0=time.time(), log=[])
        threading.Thread(target=_work, args=(o,), daemon=True).start()


def stop():
    JOB['state'] = 'stopped'
    p = _PROC.get('p')
    if p:
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(p.pid)], capture_output=True)
    _log('사용자가 멈춤')


def viz(since=0, limit=30):
    """실시간 시각화 신호(soma_flow.synthesis.viz). since = 이미 받은 줄 수"""
    p = JOB.get('viz')
    if not p or not os.path.exists(p):
        return dict(n=0, items=[])
    try:
        lines = open(p, encoding='utf-8').read().splitlines()
    except OSError:
        return dict(n=since, items=[])
    out = []
    for l in lines[since:since + limit]:
        try:
            out.append(json.loads(l))
        except Exception:
            pass
    return dict(n=since + len(lines[since:since + limit]), total=len(lines), items=out)


def status():
    d = {k: v for k, v in JOB.items() if k != 'opt'}
    if 't0' in d:
        d['elapsed'] = round((d.get('t1') or time.time()) - d['t0'])
    return d


def history(n=30):
    out = []
    try:
        ds = sorted((os.path.join(COVERS, x) for x in os.listdir(COVERS) if not x.startswith('_')),
                    key=os.path.getmtime, reverse=True)
    except OSError:
        ds = []
    for d in ds:
        if os.path.isfile(os.path.join(d, 'soma_cover.wav')):
            out.append(dict(name=os.path.basename(d), t=time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(d))),
                            has_viz=os.path.isfile(os.path.join(d, 'viz.jsonl')),
                            files=[f for f in OUTS if os.path.exists(os.path.join(d, f))]))
        if len(out) >= n:
            break
    return out


def viz_of(name, limit=120):
    if not re.fullmatch(r'[\w.+\-]+', name):
        return dict(items=[])
    p = os.path.join(COVERS, name, 'viz.jsonl')
    if not os.path.isfile(p):
        return dict(items=[])
    items = []
    for l in open(p, encoding='utf-8').read().splitlines()[-limit:]:
        try:
            items.append(json.loads(l))
        except Exception:
            pass
    return dict(name=name, items=items)


def file_path(name, f):
    if f not in OUTS or not re.fullmatch(r'[\w.+\-]+', name):
        return None
    p = os.path.join(COVERS, name, f)
    return p if os.path.isfile(p) else None
