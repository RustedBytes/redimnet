"""Reference outputs of torchaudio.functional.resample for the Rust tests."""
import os, sys
import numpy as np, torch, torchaudio

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1)
for sr in (8000, 22050, 44100, 48000):
    x = rng.standard_normal(int(sr * 0.37)).astype(np.float32) * 0.3
    y = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()
    x.astype("<f4").tofile(os.path.join(out, f"in_{sr}.f32"))
    y.astype("<f4").tofile(os.path.join(out, f"out_{sr}.f32"))
    print(sr, x.shape, y.shape)
