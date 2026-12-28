"""Run the reference PyTorch ReDimNet2 on a test signal and dump inputs/outputs for the Rust tests.

usage: python scripts/make_reference.py CHECKPOINT.pt OUT_DIR [--seconds 3.0] [--wav file.wav]

Writes OUT_DIR/{feat,emb}.f32 (little-endian float32) and OUT_DIR/meta.json; the input signal
goes to OUT_DIR/../signals/<name>.f32 so references that share it share one file.
"""
import argparse, json, math, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from redimnet2.redimnet2 import ReDimNet2Wrap  # noqa: E402


def test_signal(seconds, sr=16000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 120 + 40 * np.sin(2 * math.pi * 0.7 * t)
    phase = 2 * math.pi * np.cumsum(f0) / sr
    voiced = sum(np.sin(k * phase) / k for k in range(1, 20))
    env = 0.5 + 0.5 * np.sin(2 * math.pi * 3 * t) ** 2
    x = 0.3 * env * voiced + 0.02 * rng.standard_normal(t.shape)
    return x.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--wav")
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = ReDimNet2Wrap(**sd["model_config"])
    res = model.load_state_dict(sd["state_dict"])
    assert not res.missing_keys and not res.unexpected_keys, res
    model.eval()

    if args.wav:
        import soundfile as sf
        wav, sr = sf.read(args.wav, dtype="float32", always_2d=True)
        assert sr == 16000, sr
        wav = wav.mean(axis=1)
    else:
        wav = test_signal(args.seconds)
    x = torch.from_numpy(wav)[None]
    with torch.no_grad():
        feat = model.spec(x)
        emb = model(x)
    os.makedirs(args.out, exist_ok=True)
    signal = os.path.splitext(os.path.basename(args.wav))[0] if args.wav else f"synthetic_{args.seconds}s"
    signals = os.path.join(os.path.dirname(os.path.abspath(args.out)), "signals")
    os.makedirs(signals, exist_ok=True)
    x.numpy().astype("<f4").tofile(os.path.join(signals, f"{signal}.f32"))
    for name, arr in [("feat", feat), ("emb", emb)]:
        arr.numpy().astype("<f4").tofile(os.path.join(args.out, f"{name}.f32"))
    meta = {
        "checkpoint": os.path.basename(args.ckpt), "signal": f"{signal}.f32",
        "wav": list(x.shape), "feat": list(feat.shape), "emb": list(emb.shape),
        "torch": torch.__version__,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
