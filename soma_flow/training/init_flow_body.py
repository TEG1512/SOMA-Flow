"""V8 통합 flow 시작점 정리: v7 이 빈 몸 학습으로 배운 '원곡 음색 베끼기' 버릇을 공유 본체에서 지운다.
  · 공유 멜 flow 본체(inp · f0p · temb · blocks · norm · out) ← v6b 통합 flow (버릇이 없던 본체, 커버 뒤집힘 7/122)
  · 말하기 입구(hid · kind · inpos · gemb)와 음높이 flow ← v7 그대로 (512차원 Speaker 표현용)
  · 노래 입구 cproj · cmix · loud ← v6b
  · 노래 몸 MLP: v6b 의 258→256→256 을 v7 크기 258→512→512 에 '똑같이 계산되게' 끼움
      은닉 512 중 앞 256 = v6b 1층, 나머지 0 (SiLU(0)=0 이라 영향 없음)
      출력: v7 공유 gemb(W7) 를 거친 값이 v6b gemb(W6) 와 같아지게 A = pinv(W7)·W6, c = pinv(W7)·(b6 − b7)
  · 블록 몸 변조(bmod) 0 · 빈 몸·기울기 반전 머리는 새로(V8 은 빈 몸 학습 끔)
train_flow7 이 LUNA_FLOW_BODY_FROM=v6b 일 때 처음 시작할 때 한 번 부른다."""
import torch

SHARED = ("inp", "f0p", "temb", "blocks", "norm", "out")


@torch.no_grad()
def apply(P, S, src6, log=print):
    p6, s6 = src6["P"], src6["S"]
    mel = P.mel.state_dict()
    n = 0
    for k, v in p6.items():
        if not k.startswith("mel."):
            continue
        kk = k[4:]
        if kk.split(".")[0] in SHARED and kk in mel and mel[kk].shape == v.shape:
            mel[kk].copy_(v); n += 1
    P.mel.load_state_dict(mel)
    sd = S.state_dict()
    m = 0
    if getattr(S, "_sep_gemb", False):
        # 노래 전용 gemb(256→512) + body(258→256→256) 분리: v6b 원본 가중치를 100% 무손실 복사 (릿지 오차·노름 축소 없음)
        for k, v in s6.items():
            if k.split(".")[0] in ("cproj", "cmix", "loud", "body") and k in sd and sd[k].shape == v.shape:
                sd[k].copy_(v); m += 1
        for k in ("gemb.weight", "gemb.bias"):
            sd[k].copy_(p6["mel." + k]); m += 1
        for k in sd:
            if k.startswith("bmod.") or k.startswith("art.2."):   # 발성 기관 입구 마지막 층 0 → 출발은 v6b 그대로
                sd[k].zero_()
        S.load_state_dict(sd)
        dev = sd["body.0.weight"].device
        z = torch.randn(4, sd["body.0.weight"].shape[1], device=dev)
        import torch.nn.functional as F
        W6, b6 = p6["mel.gemb.weight"].float().to(dev), p6["mel.gemb.bias"].float().to(dev)
        g6 = F.linear(F.linear(F.silu(F.linear(z, s6["body.0.weight"].float().to(dev), s6["body.0.bias"].float().to(dev))),
                               s6["body.2.weight"].float().to(dev), s6["body.2.bias"].float().to(dev)), W6, b6)
        g7 = S.gemb(S.body(z)).float()
        err = float((g6 - g7).abs().mean() / g6.abs().mean())
        log(f"[본체 정리] 노래 전용 gemb 분리 · 공유 본체 {n}개 ← v6b · 노래 입구+body+gemb {m}개 ← v6b 무손실(상대 오차 {err:.2e}) · bmod {'있음' if S.bmod is not None else '없음'} · 발성 기관 입구 {'있음(0 시작)' if getattr(S, 'art', None) is not None else '없음'}", flush=True)
        return err
    for k, v in s6.items():
        if k.split(".")[0] in ("cproj", "cmix", "loud") and k in sd and sd[k].shape == v.shape:
            sd[k].copy_(v); m += 1
    W7, b7 = P.mel.gemb.weight.float(), P.mel.gemb.bias.float()
    W6, b6 = p6["mel.gemb.weight"].float().to(W7.device), p6["mel.gemb.bias"].float().to(W7.device)
    # pinv 는 W7 최소 특이값(3e-4) 때문에 가중치를 ~60배 키워 S2 노래 손실을 발산시켰다(11/29) → 릿지 정규화
    import os
    lam = float(os.environ.get('LUNA_BODY_RIDGE', '0.01'))
    Pi = torch.linalg.solve(W7.T @ W7 + lam * torch.eye(W7.shape[1], device=W7.device), W7.T)
    A, c = Pi @ W6, Pi @ (b6 - b7)
    h = s6["body.0.weight"].shape[0]
    dev = W7.device
    w0, b0 = torch.zeros_like(sd["body.0.weight"]), torch.zeros_like(sd["body.0.bias"])
    w0[:h] = s6["body.0.weight"].to(dev); b0[:h] = s6["body.0.bias"].to(dev)
    w2, b2 = torch.zeros_like(sd["body.2.weight"]), torch.zeros_like(sd["body.2.bias"])
    w2[:, :h] = (A @ s6["body.2.weight"].float().to(dev)).to(w2.dtype)
    b2[:] = (A @ s6["body.2.bias"].float().to(dev) + c).to(b2.dtype)
    sd.update({"body.0.weight": w0, "body.0.bias": b0, "body.2.weight": w2, "body.2.bias": b2})
    for k in sd:
        if k.startswith("bmod."):
            sd[k].zero_()
    S.load_state_dict(sd)
    # 확인: 같은 몸 벡터에서 v6b 의 gemb(body) 와 지금 gemb(body) 차이
    z = torch.randn(4, sd["body.0.weight"].shape[1], device=dev)
    import torch.nn.functional as F
    g6 = F.linear(F.linear(F.silu(F.linear(z, s6["body.0.weight"].float().to(dev), s6["body.0.bias"].float().to(dev))),
                           s6["body.2.weight"].float().to(dev), s6["body.2.bias"].float().to(dev)), W6, b6)
    g7 = P.mel.gemb(S.body(z.to(w0.dtype)).float() if False else S.body(z)).float()
    err = float((g6 - g7).abs().mean() / g6.abs().mean())
    log(f"[본체 정리] 릿지 λ={lam} · 몸 출력층 노름 {float(w2.norm()):.1f} · 공유 본체 {n}개 텐서 ← v6b · 노래 입구 {m}개 ← v6b · 몸 MLP v6b 이식(상대 오차 {err:.2e}) · bmod 0", flush=True)
    return err
