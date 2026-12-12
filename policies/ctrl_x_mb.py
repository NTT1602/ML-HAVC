"""CtrlXMB -- CtrlX whose learned dynamics model is refit by model-based RL (rl/mbrl.py).

CtrlX plans one step ahead with Wu's zone model: an implicit heat balance identified online,
plus a learned correction, the "residual ensemble" (two MLPs, 18 -> 256 -> 256 -> 1, trained by
Wu on the round-1 simulator; policies/wu_weights.py). CtrlXMB swaps that ensemble for members
trained by rl/mbrl.py on transitions collected by the agent itself on the round-2 ("corrected")
simulator. Nothing else changes: same planner, same guards (alpha, correction_limit,
disagreement_limit), same PARAMS.

PARAMS
  mb_model_dir   directory with member_0.npz, member_1.npz (relative to the repository root);
                 "" = Wu's original members, i.e. CtrlX step for step
"""
from __future__ import annotations

from pathlib import Path

try:  # packaged notebook
    from ctrl_x import CtrlX
    from wu_core import ResidualEnsemble
except ImportError:
    from .ctrl_x import CtrlX
    from .wu_core import ResidualEnsemble

_ROOT = Path(__file__).resolve().parents[1]
_CACHE: dict = {}


def load_ensemble(model_dir: str) -> ResidualEnsemble:
    path = Path(model_dir)
    if not path.is_absolute():
        path = _ROOT / path
    key = str(path)
    if key not in _CACHE:
        members = sorted(path.glob("member_*.npz"))
        if len(members) < 2:
            raise FileNotFoundError(f"need >= 2 member_*.npz in {path}")
        _CACHE[key] = ResidualEnsemble(members)
    return _CACHE[key]


class CtrlXMB(CtrlX):
    name = "ctrl_x_mb"
    PARAMS = {**CtrlX.PARAMS, "mb_model_dir": ""}

    def __init__(self, building_meta_data, action_spec=None):
        model_dir = str(self.PARAMS.get("mb_model_dir") or "")
        super().__init__(building_meta_data, action_spec)
        if model_dir:
            self.ensemble = load_ensemble(model_dir)
