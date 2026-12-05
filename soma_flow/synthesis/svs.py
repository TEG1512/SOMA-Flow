"""SOMA Flow V8 SVS — 원곡 없이 가사 + 음표로 노래하기 (V8_PLAN 2-1).
음절마다 음표 하나: 길이는 악보대로(자음 3프레임, 나머지는 모음·받침이 채움), 음표 높이는 Speaker8 음표 입구로,
비브라토·꺾기는 운율 flow·음높이 flow 가 그린다. 소리는 말하기와 같은 통합 flow + 보코더.
사용(시험): python -m soma_flow.synthesis.svs "도 레 미 파 솔" --notes 60,62,64,65,67 --beats 1,1,1,1,2 --bpm 100 [--out x.wav]
코드에서: sing_score(V, [("안",60,0.5),("녕",62,0.5),...])  V = soma_flow.synthesis.infer.Voice (v8 세대)"""
import argparse

import numpy as np
import torch

HOP = 512 / 44100
CONS_F = 3


def plan(syls):
    """[(음절, midi, 초)] → (글자, 음소별 길이(프레임), 음소별 midi, 음표 있음)"""
    from soma_flow.text.korean import KIND, to_ids
    text = "".join(s for s, _, _ in syls)
    ids, _ = to_ids(text)
    kinds = [KIND[i] for i in ids]
    # 음소를 음절에 차례로 나눔: 경계 기호(KIND 0)는 음표 없음
    per = []
    for s, _, _ in syls:
        n = sum(1 for i in to_ids(s)[0] if KIND[i] != 0)
        per.append(max(1, n))
    dur = np.zeros(len(ids), np.float32); mid = np.zeros(len(ids), np.float32); has = np.zeros(len(ids), np.float32)
    k = 0
    j = 0
    while j < len(ids) and k < len(syls):
        if kinds[j] == 0:
            j += 1; continue
        idx = []
        while j < len(ids) and len(idx) < per[k]:
            if kinds[j] != 0:
                idx.append(j)
            j += 1
        tot = max(1, int(round(syls[k][2] / HOP)))
        cons = [i for i in idx if kinds[i] in (1, 2)]
        rest = [i for i in idx if i not in cons] or idx[-1:]
        for i in cons:
            dur[i] = CONS_F
        left = max(len(rest), tot - CONS_F * len(cons))
        v = [i for i in rest if kinds[i] == 3] or rest
        for i in rest:
            dur[i] = 2 if (i not in v and kinds[i] == 4) else 0
        left -= int(dur[rest].sum())
        for i in v:
            dur[i] = max(1, left // len(v))
        for i in idx:
            mid[i] = syls[k][1]; has[i] = 1
        k += 1
    dur[(dur == 0) & (np.array(kinds) == 0)] = 1         # 시작·끝 경계 짧게
    return text, dur, mid, has


def sing_score(V, syls, emotion="neutral", style="anime", pitch_temp=0.6, pitch_range=1.0, register_hz=None):
    """V: soma_flow.synthesis.infer.Voice (Speaker8 를 읽은 세대). syls: [(음절, MIDI, 초)]
    말하기용 음역 고정·억양 확대(pitch_range=1.6)·문장 분할·비언어 치환·대화 문맥을 끄고 악보 음표를 따른다."""
    from soma_flow.models.speaker import ProsodySampler8, note_vec
    M = V.M
    if not hasattr(M, "note"):
        raise RuntimeError("이 세대 모델에는 음표 입구가 없습니다(V8 이상 필요)")
    text, dur, mid, has = plan(syls)
    dev = next(M.parameters()).device
    M._note_ph = note_vec(torch.from_numpy(mid)[None].to(dev), torch.from_numpy(has)[None].to(dev))
    orig = V.dur_flow
    try:
        V.dur_flow = samp = ProsodySampler8(M, fixed_dur=torch.from_numpy(dur)[None].to(dev))
        y = V.synth(text, emotion=emotion, style=style, pitch_temp=pitch_temp,
                    pitch_range=pitch_range, register_hz=register_hz, register_keep=1.0,
                    split=False, nv=False, use_ctx=False)
        if not getattr(samp, "fixed_used", False):     # 합성 쪽 음소 수가 악보와 다르면 음표·길이가 조용히 무시되고 '말하기'가 된다
            raise RuntimeError(f"악보 음소 {len(dur)}개와 합성 음소 수가 달라 음표가 적용되지 않았습니다: {text!r}")
    finally:
        V.dur_flow = orig
        M._note_ph = None
    return np.asarray(y[0] if isinstance(y, tuple) else y, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lyrics", help="음절을 띄어 쓴 가사")
    ap.add_argument("--notes", required=True, help="MIDI 번호, 쉼표로")
    ap.add_argument("--beats", default=None, help="박 수, 쉼표로(기본 모두 1)")
    ap.add_argument("--bpm", type=float, default=100)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--out", default="svs_test.wav")
    a = ap.parse_args()
    import os
    import soundfile as sf
    os.environ.setdefault("LUNA_GEN", "v8")
    from soma_flow.synthesis.infer import Voice
    syl = a.lyrics.split()
    nt = [int(x) for x in a.notes.split(",")]
    bt = [float(x) for x in a.beats.split(",")] if a.beats else [1.0] * len(syl)
    assert len(syl) == len(nt) == len(bt), "음절·음표·박 수가 같아야 합니다"
    V = Voice(a.dev)
    y = sing_score(V, [(s, n, b * 60 / a.bpm) for s, n, b in zip(syl, nt, bt)])
    sf.write(a.out, y, 44100)
    print("저장:", a.out, f"{len(y) / 44100:.1f}초")


if __name__ == "__main__":
    main()
