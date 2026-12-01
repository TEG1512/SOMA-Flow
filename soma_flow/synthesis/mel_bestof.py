"""멜 공간 다중 테이크 Best-of 선택 (Viterbi 히스테리시스 + 경계 무음/저에너지 스냅 + 코사인 멜 블렌딩).

기존 파형 기반 best_of_worker 는:
  1) 0.5초 창마다 비상관 파형을 잦게 교체 + 0.1초 구간 교체로 25ms 파형 교차접합을 수백 회 삽입
     → 위상 단절로 UTMOS 하락 · 가사 CER 악화 · 40ms 스파이크 증가
  2) 원곡 유성 구간에서 테이크가 무성 끊김(NaN)을 내면 제외해 오히려 만점(err=0)을 주는 결함
     → 700Hz+ 고음 무성 끊김 악화

이 모듈은 모든 테이크의 멜 스펙트로그램(128, NF)을 유지한 채:
  1) RMVPE 기반 음정 오차 + 유성 끊김(dropout) 페널티 + 가짜 유성 누출 + 40ms 스파이크 페널티 + 미세 배음 선명도 점수를 계산
  2) Viterbi DP 로 전역 최적 테이크 시퀀스를 구하되, 쉼/무성 경계에서는 전환 비용을 낮추고 모음 한가운데에서는 전환 비용을 높여
     불필요한 잦은 교체를 차단
  3) 전환 지점을 전후 ±140ms 안의 최저 에너지/무성 프레임에 스냅한 뒤 짧은 코사인 크로스페이드로 멜 공간에서 매끄럽게 합치고,
     단 한 번의 문맥 패딩 청크 BigVGAN 보코딩으로 파형 위상 단절을 원천 제거한다.
"""
import numpy as np
from scipy.signal import medfilt

from soma_flow.synthesis.pitch_rmvpe import slice_f0_mel


def _frame_rms(trk, nf, hop=512):
    """입력 보컬 trk 에서 멜 프레임 단위(hop=512) RMS (nf,) 를 계산."""
    x = np.asarray(trk, np.float32)
    need = nf * hop
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)))
    else:
        x = x[:need]
    blk = x.reshape(nf, hop)
    return np.sqrt((blk * blk).mean(axis=1) + 1e-12).astype(np.float32)


def _spike_flags_mel(f10ms, nf, sr=44100, hop=512):
    """10ms F0 에서 9프레임 중앙값 대비 >6반음 급튐 프레임(40ms 스파이크)을 찾아 멜 프레임 마스크(bool, nf)로 사상."""
    o = np.asarray(f10ms, np.float64)
    if len(o) < 9:
        return np.zeros(nf, dtype=bool)
    v = o > 50.0
    med = medfilt(o, 9)
    jump = v & (med > 50.0) & (np.abs(12.0 * np.log2(np.maximum(o, 1.0) / np.maximum(med, 1.0))) > 6.0)
    t = (np.arange(nf, dtype=np.float64) + 0.5) * hop / float(sr)
    idx = np.clip(np.round(t / 0.01).astype(np.int64), 0, len(jump) - 1)
    return jump[idx]


def _mel_clarity_cost(mel, a, b, rv):
    """유성 구간 배음 대비(낮을수록 뭉개짐)와 프레임 간 급격한 에너지 떨림(flutter)을 미세 타이브레이커 점수로 환산."""
    if not rv.any():
        return 0.0
    sub = mel[12:88, a:b][:, rv]
    if sub.shape[1] < 2:
        return 0.0
    harm_std = float(sub.std(axis=0).mean())
    e = mel[16:96, a:b].mean(axis=0)
    jitter = float(np.abs(np.diff(e, n=2)).mean()) if len(e) >= 4 else 0.0
    return 0.04 * (jitter - 0.15 * harm_std)


def select_best_mel(
    mels,
    has_list,
    f0_takes,
    f0_ref,
    trk,
    key_st=0.0,
    sr=44100,
    hop=512,
    win_s=0.5,
    switch_pause=0.08,
    switch_voiced=0.38,
    xfade_f=6,
    snap_f=12,
):
    """여러 테이크의 멜을 Viterbi 히스테리시스 + 경계 스냅으로 멜 공간에서 결합한다."""
    N = len(mels)
    if N == 0:
        raise ValueError("mels 가 비어 있습니다")
    NF = min(m.shape[1] for m in mels)
    if N == 1 or NF < 8:
        return mels[0][:, :NF].astype(np.float32), has_list[0][:NF].copy(), dict(
            choice={"0": 100}, switches=0, bad=0, rescued_spikes=0, rescued_drops=0, mode="mel"
        )

    mels = [m[:, :NF].astype(np.float32) for m in mels]
    has_list = [np.asarray(h[:NF], dtype=bool) for h in has_list]
    has_any = np.logical_or.reduce(has_list)

    f_ref_tgt = np.asarray(f0_ref, np.float32) * float(2.0 ** (key_st / 12.0))
    f_ref_m = slice_f0_mel(f_ref_tgt, 0, NF, sr=sr)
    f_takes_m = [slice_f0_mel(f, 0, NF, sr=sr) for f in f0_takes]
    sp_takes_m = [_spike_flags_mel(f, NF, sr=sr, hop=hop) for f in f0_takes]

    rms_m = _frame_rms(trk, NF, hop=hop)
    nz = rms_m[rms_m > 1e-6]
    p95_rms = float(np.percentile(nz, 95)) if len(nz) else 1.0
    sil_thr = 0.08 * p95_rms
    dip_thr = 0.16 * p95_rms

    W_f = max(16, int(round(win_s * sr / hop)))
    bounds = list(range(0, NF, W_f))
    if bounds[-1] < NF:
        bounds.append(NF)
    if len(bounds) >= 3 and (bounds[-1] - bounds[-2]) < W_f // 3:
        bounds[-2] = bounds[-1]
        bounds.pop()
    NW = len(bounds) - 1

    cost = np.zeros((NW, N), np.float64)
    pitch_err_mat = np.zeros((NW, N), np.float64)
    drop_cnt_mat = np.zeros((NW, N), np.int32)
    spike_cnt_mat = np.zeros((NW, N), np.int32)

    for w in range(NW):
        a, b = bounds[w], bounds[w + 1]
        r = f_ref_m[a:b]
        rv = r > 50.0
        n_rv = int(rv.sum())
        vfrac = n_rv / float(max(1, b - a))
        sil = (~rv) & (rms_m[a:b] < sil_thr)
        n_sil = int(sil.sum())

        for j in range(N):
            o = f_takes_m[j][a:b]
            ov = o > 50.0
            if n_rv >= 3:
                both = rv & ov
                drop = rv & (~ov)
                err_sum = 0.0
                if both.any():
                    err_sum += float(np.minimum(np.abs(12.0 * np.log2(o[both] / r[both])), 4.0).sum())
                n_drop = int(drop.sum())
                if n_drop > 0:
                    hi_drop = int((drop & (r >= 600.0)).sum())
                    lo_drop = n_drop - hi_drop
                    err_sum += 2.5 * lo_drop + 3.2 * hi_drop
                p_cost = err_sum / float(n_rv)
                drop_cnt_mat[w, j] = n_drop
            else:
                p_cost = 0.0
            pitch_err_mat[w, j] = p_cost

            leak_cost = 1.5 * float(ov[sil].mean()) if n_sil >= 3 else 0.0
            n_sp = int(sp_takes_m[j][a:b].sum())
            spike_cnt_mat[w, j] = n_sp
            sp_cost = 1.6 * min(3, n_sp)
            clar_cost = _mel_clarity_cost(mels[j], a, b, rv)

            miss_pen = 0.5 if (n_rv >= 3 and not has_list[j][a:b].any()) else 0.0
            tie_bias = 0.004 * j
            cost[w, j] = (0.35 + 0.65 * vfrac) * p_cost + leak_cost + sp_cost + clar_cost + miss_pen + tie_bias

    trans_pen = np.full(max(0, NW - 1), switch_voiced, np.float64)
    for w in range(1, NW):
        fb = bounds[w]
        lo = max(0, fb - 6)
        hi = min(NF, fb + 6)
        has_pause = bool((f_ref_m[lo:hi] <= 50.0).any() or (rms_m[lo:hi].min() < dip_thr))
        trans_pen[w - 1] = switch_pause if has_pause else switch_voiced

    dp = np.zeros((NW, N), np.float64)
    ptr = np.zeros((NW, N), np.int32)
    dp[0] = cost[0]
    for w in range(1, NW):
        tp = trans_pen[w - 1]
        for j in range(N):
            cand = dp[w - 1] + tp
            cand[j] -= tp
            best_prev = int(np.argmin(cand))
            dp[w, j] = cand[best_prev] + cost[w, j]
            ptr[w, j] = best_prev

    choice = np.zeros(NW, np.int32)
    choice[-1] = int(np.argmin(dp[-1]))
    for w in range(NW - 2, -1, -1):
        choice[w] = ptr[w + 1, choice[w + 1]]

    runs = []
    cur = int(choice[0])
    s_w = 0
    for w in range(1, NW):
        if int(choice[w]) != cur:
            runs.append([cur, bounds[s_w], bounds[w]])
            cur = int(choice[w])
            s_w = w
    runs.append([cur, bounds[s_w], bounds[NW]])

    half_xf = max(1, xfade_f // 2)
    snapped_cuts = []
    prev_cut = half_xf + 1
    for idx in range(len(runs) - 1):
        raw_cut = runs[idx][2]
        nxt_limit = (runs[idx + 1][2] - half_xf - 2) if idx + 1 < len(runs) - 1 else (NF - half_xf - 2)
        lo = max(prev_cut + half_xf + 1, raw_cut - snap_f)
        hi = min(nxt_limit, raw_cut + snap_f)
        if lo < hi:
            unv_bonus = (f_ref_m[lo:hi] > 50.0).astype(np.float32) * (p95_rms * 2.0)
            score_f = rms_m[lo:hi] + unv_bonus
            best_c = lo + int(np.argmin(score_f))
        else:
            best_c = raw_cut
        snapped_cuts.append(best_c)
        runs[idx][2] = best_c
        runs[idx + 1][1] = best_c
        prev_cut = best_c

    W_mat = np.zeros((N, NF), np.float32)
    for idx, (j, a, b) in enumerate(runs):
        if b <= a:
            continue
        W_mat[j, a:b] = 1.0

    for idx, c in enumerate(snapped_cuts):
        j_l = runs[idx][0]
        j_r = runs[idx + 1][0]
        a = max(0, c - half_xf)
        b = min(NF, c + half_xf)
        L = b - a
        if L <= 1:
            continue
        fade_r = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, L, dtype=np.float32)))
        W_mat[:, a:b] = 0.0
        W_mat[j_l, a:b] = 1.0 - fade_r
        W_mat[j_r, a:b] = fade_r

    w_sum = np.maximum(W_mat.sum(axis=0), 1e-6)
    W_mat /= w_sum[None, :]

    SIL_LOG = float(np.log(1e-5))
    mel_best = np.zeros((128, NF), np.float32)
    for j in range(N):
        if W_mat[j].any():
            mel_best += mels[j] * W_mat[j][None, :]
    mel_best[:, ~has_any] = SIL_LOG

    bad = int((pitch_err_mat.min(axis=1) > 0.6).sum())
    switches = len(runs) - 1
    rescued_spikes = int(sum(max(0, int(spike_cnt_mat[w, 0]) - int(spike_cnt_mat[w, choice[w]])) for w in range(NW)))
    rescued_drops = int(sum(max(0, int(drop_cnt_mat[w, 0]) - int(drop_cnt_mat[w, choice[w]])) for w in range(NW)))
    choice_pct = {str(j): round(float((choice == j).mean()) * 100) for j in range(N)}
    info = dict(
        mode="mel",
        choice=choice_pct,
        switches=switches,
        n_windows=NW,
        bad=bad,
        rescued_spikes=rescued_spikes,
        rescued_drops=rescued_drops,
        take_mean_cost=[round(float(cost[:, j].mean()), 3) for j in range(N)],
        chosen_mean_cost=round(float(np.mean([cost[w, choice[w]] for w in range(NW)])), 3),
    )
    return mel_best, has_any, info
