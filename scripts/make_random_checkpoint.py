"""Save a randomly initialised ReDimNet2Wrap checkpoint, to test options no released model uses.

usage: python scripts/make_random_checkpoint.py OUT.pt '{"C": 8, "dual_agg": true, ...}'
"""
import json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from redimnet2.redimnet2 import ReDimNet2Wrap  # noqa: E402

out, overrides = sys.argv[1], json.loads(sys.argv[2])
cfg = dict(C=8, F=72, causal="none", feat_type="tf", embed_dim=64,
           spec_params=dict(do_spec_aug=False, do_preemph=True, norm_signal=True))
cfg.update(overrides)
if "stages_setup" in cfg:
    cfg["stages_setup"] = [((s[0][0], s[0][1]), s[1], s[2], [tuple(k) for k in s[3]], s[4])
                           for s in cfg["stages_setup"]]
torch.manual_seed(0)
model = ReDimNet2Wrap(**cfg)
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith(".w"):
            p.copy_(torch.randn_like(p))  # aggregation logits
        elif p.ndim == 1:
            p.copy_((1.0 if name.endswith("weight") else 0.0) + 0.2 * torch.randn_like(p))
    for name, b in model.named_buffers():
        if name.endswith("running_mean"):
            b.copy_(0.1 * torch.randn_like(b))
        elif name.endswith("running_var"):
            b.copy_(0.5 + torch.rand_like(b))
torch.save({"model_config": cfg, "state_dict": model.state_dict()}, out)
print(out)
