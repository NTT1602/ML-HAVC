# Third-party controller, copied for local evaluation only (not our work):
#   "Yes, RL Can Run a Building: Residual PPO", Kaggle notebook alexchilton/yes-rl-can-run-a-building-residual-ppo.
#   Weights and code come from the Kaggle dataset alexchilton/smart-buildings-residual-rl (Apache-2.0), checkpoint
#   fa2_all_from_s3_8m@7004160 (dataset version of 2026-11-07). They are stored unmodified in ext/alex_residual_rl/.
#   The base rule is zt by malyshevdanil (Apache-2.0) plus an off-hours rule; it builds on the organisers'
#   PIDWaterResetPolicy.
# Packaging only, no change to the policy:
#   - the package's files are copied into ext/alex_pkg/skynet/ so that `import skynet` resolves;
#   - the checkpoint is read with torch.load(weights_only=True) (tensors and plain containers only), not with the
#     package's load(), which unpickles arbitrary objects. FlatNets.from_checkpoint then builds the same net.
"""Residual PPO of alexchilton, as a module:Class for sbx.evalrun.

    SkynetRL     the shipped policy: zt_off_all rule + the 7.0M-step residual network (round-2 board 0.01109)
    SkynetRule   the same object with the network's three output heads zeroed: exactly the rule under the RL,
                 which is the policy at step 0 of every one of its training runs
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "ext" / "alex_residual_rl"
PKG = ROOT / "ext" / "alex_pkg"
FILES = ("__init__.py", "base.py", "features.py", "nets.py", "policy.py", "zt_controller.py")
CKPT = SRC / "skynet.pt"


def _install():
    d = PKG / "skynet"
    if not all((d / f).exists() for f in FILES):
        d.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            shutil.copy(SRC / f, d / f)
    if str(PKG) not in sys.path:
        sys.path.insert(0, str(PKG))


def load_checkpoint(path=CKPT):
    """(net, rule params, residual scale, latch) like skynet.policy.load, without unpickling arbitrary objects."""
    import torch

    from skynet.nets import FlatNets

    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = FlatNets.from_checkpoint(ck)
    net.hold = ck["args"].get("hold", 1)
    return net, ck["params"], ck["args"]["scale"], ck["args"].get("latch", 1)


class SkynetRL:
    ZERO_HEADS = False
    CKPT = CKPT

    def __init__(self, building_meta_data, action_spec, *args, **kwargs):
        _install()
        import torch

        torch.set_num_threads(1)
        from smart_buildings import evaluate
        from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
        from skynet.policy import SkynetPolicy

        net, params, scale, latch = load_checkpoint(self.CKPT)
        if self.ZERO_HEADS:
            with torch.no_grad():
                for head in (net.zone_mu, net.ahu_mu, net.plant_mu):
                    head.weight.zero_()
                    head.bias.zero_()
        self.p = SkynetPolicy(building_meta_data, action_spec, net, params, scale, PIDWaterResetPolicy,
                              evaluate.validate_action, latch)

    def get_action(self, obs):
        return self.p.get_action(obs)


class SkynetRule(SkynetRL):
    """The rule alone (network heads zeroed => zero residual, switch votes in the dead zone)."""
    ZERO_HEADS = True
