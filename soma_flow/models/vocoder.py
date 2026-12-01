"""BigVGAN-v2 (NVIDIA, MIT) 44.1kHz 128-band 보코더 래퍼.
멜 스펙트로그램(128, hop 512) <-> 파형. 학습 데이터 특징 추출과 합성에 똑같은 함수를 쓴다."""
import os
import sys

import torch

BV_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "third_party", "BigVGAN")
if BV_DIR not in sys.path:
    sys.path.insert(0, BV_DIR)

NAME = "nvidia/bigvgan_v2_44khz_128band_512x"
SR, HOP, NMEL = 44100, 512, 128
_m = {}


def _raw():
    if "raw" not in _m:
        import bigvgan
        _m["raw"] = bigvgan.BigVGAN.from_pretrained(NAME, use_cuda_kernel=False)
    return _m["raw"]


def hparams():
    return _m["h"] if "h" in _m else _raw().h


def mel(wav):
    """wav: (B,T) float 텐서(-1~1, 44.1kHz) → (B,128,F) 로그 멜"""
    from meldataset import mel_spectrogram
    h = hparams()
    return mel_spectrogram(wav, h.n_fft, h.num_mels, h.sampling_rate, h.hop_size, h.win_size, h.fmin, h.fmax)


def model(dev):
    k = str(dev)
    if k not in _m:
        import bigvgan
        m = _m.pop("raw", None) or bigvgan.BigVGAN.from_pretrained(NAME, use_cuda_kernel=False)
        _m["h"] = m.h
        from soma_flow.synthesis.checkpoints import p as _p
        ft = _p("bigvgan_ft.pt")
        if os.path.exists(ft) and os.environ.get("LUNA_VOCODER_FT", "1") != "0":   # 소마 멜로 추가 학습한 보코더
            m.load_state_dict(torch.load(ft, map_location="cpu")["G"])
        m.remove_weight_norm()
        _m[k] = m.eval().to(dev)
    return _m[k]


@torch.inference_mode()
def vocode(m_spec, dev):
    """m_spec: (128,F) 또는 (1,128,F) → numpy 파형"""
    if m_spec.dim() == 2:
        m_spec = m_spec[None]
    y = model(dev)(m_spec.to(dev).float())[0, 0]
    return y.float().cpu().numpy()
