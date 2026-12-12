"""Scoring side of the two-notebook end-to-end pipeline, all on Kaggle.

  notebook A (training)   runs e2e_train.py on Kaggle: SAC on pid_water, the competition's own
                          simulator and training scenarios; output e2e_train/actor_final.npz
  notebook B (submission) has notebook A's output attached as input; this module loads that
                          actor and serves pid_water + the hourly SAC residual.

Every scenario uses the same frozen actor. Torch is not needed here: the actor is three small
matrices in numpy. If the residual raises on some building, that scenario continues with u = 0
(pid_water itself) instead of the wrapper's mid-range fallback.
"""
from __future__ import annotations

import hashlib
import json
import os
import traceback
from pathlib import Path

import numpy as np

import e2e_core as core

ACTOR_ENV = "E2E_ACTOR"
_CACHE: dict = {}


def locate_training_output(roots, max_depth: int = 6):
    """Find <...>/e2e_train/actor_final.npz under `roots` whose status.json says phase "done".
    Returns (actor_path, status) of the newest match, or (None, None)."""
    hits = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        base = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            depth = len(Path(dirpath).parts) - base
            if depth >= max_depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if d not in ("smart_buildings", "kaggle_evaluation")]
            if Path(dirpath).name == "e2e_train" and "actor_final.npz" in filenames:
                try:
                    status = json.loads((Path(dirpath) / "status.json").read_text())
                except Exception:
                    status = {}
                if status.get("phase") == "done":
                    hits.append((float(status.get("heartbeat_unix", 0.0)), Path(dirpath) / "actor_final.npz", status))
    if not hits:
        return None, None
    hits.sort(key=lambda h: h[0])
    return hits[-1][1], hits[-1][2]


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_actor():
    """The actor every scenario uses (loaded once per process from $E2E_ACTOR)."""
    if "actor" in _CACHE:
        return _CACHE["actor"]
    path = os.environ.get(ACTOR_ENV)
    actor = None
    try:
        actor = core.NumpyActor.load(path)
        u = actor(np.zeros(core.N_FEAT, np.float32))
        if u.shape != (core.N_ACT,) or not np.all(np.isfinite(u)):
            raise ValueError(f"bad output {u!r}")
    except Exception as exc:
        print(f"[e2e] could not load the trained actor from {path!r}: {type(exc).__name__}: {exc}", flush=True)
        actor = None
    _CACHE["actor"] = actor
    return actor


class E2EPolicy:
    """pid_water with the hourly SAC residual trained on Kaggle by notebook A."""

    n_built = 0

    def __init__(self, building_meta_data, action_spec):
        actor = load_actor()
        E2EPolicy.n_built += 1
        self.ctrl = core.ResidualController(building_meta_data, action_spec, actor)
        self._warned = False
        if actor is None:
            print(f"[e2e] scenario {E2EPolicy.n_built}: NO ACTOR, pid_water (u = 0)", flush=True)

    def get_action(self, obs):
        try:
            return self.ctrl.get_action(obs)
        except Exception:
            if self.ctrl.agent is None:
                raise
            if not self._warned:
                traceback.print_exc()
                print("[e2e] residual raised; u = 0 (pid_water) for the rest of this scenario", flush=True)
                self._warned = True
            self.ctrl.agent = None
            self.ctrl.prev_u = np.zeros(core.N_ACT)
            self.ctrl.base.set_u(self.ctrl.prev_u)
            return self.ctrl.base.get_action(obs)
