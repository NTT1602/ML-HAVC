"""Fine-tune Alex Chilton's residual PPO (ext/alex_residual_rl, Apache-2.0) from his released checkpoint, with ONE
change: the training pool adds the 64 scenarios of OUR generated buildings (sims/.../building_gen_*, a second
building generator his net never saw; H3 of rlstudy/BAO_CAO.md). Everything else is his code and his checkpoint's
own settings (base zt_off_cmagen_ramp_all, d128, scale 1.0, lr 8e-5, n-steps 2048, honest bill for training,
building_train_8 held out). Our held-out buildings (building_hold_*) are never trained on.

    python -u rl/alexft_train.py --run ft_ourgen --steps 500000 [--workers 6] [--resume] [--base apex] [--init ckpt.pt]

His trainer runs unchanged from runs/alexft/root; only gen_scenarios() is replaced to return our list.
Checkpoints: runs/alexft/root/data/skynet/<run>/ckpt_<steps>.pt every --eval-every steps (no background eval).
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runs" / "alexft" / "root"
KIT = REPO / "sims" / "corrected"
os.environ["SB_KIT"] = str(KIT)


def our_gen(*_a, **_k):
    sc = KIT / "smart_buildings" / "training_scenarios"
    return [(str(b), w.name) for b in sorted(sc.glob("building_gen_*")) for w in sorted(b.iterdir())
            if (w / "config.gin").exists()]


def main():
    args = sys.argv[1:]
    run = args[args.index("--run") + 1]
    steps = args[args.index("--steps") + 1]
    workers = args[args.index("--workers") + 1] if "--workers" in args else "6"
    opt = lambda k, d: args[args.index(k) + 1] if k in args else d  # noqa: E731
    base = opt("--base", "zt_off_cmagen_ramp_all")  # "apex": ApexCrown under the residual (skynet/base.py ApexFloor, ours)
    init = opt("--init", str(ROOT / "skynet.pt"))
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import skynet_train as st
    st.gen_scenarios = our_gen
    sys.argv = ["skynet_train.py", "--run", run, "--init", init, "--steps", steps,
                "--workers", workers, "--n-steps", "2048", "--epochs", "4", "--minibatch", "256", "--lr", "8e-05",
                "--gamma", "0.995", "--lam", "0.95", "--clip", "0.2", "--reward-scale", "10.0", "--scale", "1.0",
                "--d", "128", "--depth", "2", "--seed", "4", "--max-steps", "8640", "--ckpt-every", "10",
                "--eval-every", opt("--snap-every", "250000"), "--no-eval", "--base", base, "--latch", "1",
                "--holdout", "building_train_8", "--reward", opt("--reward", "raw"), "--hold", "1"]
    if "--log-std" in args:  # exploration log-std after --init (his trainer ignores it on --resume)
        sys.argv += ["--log-std", opt("--log-std", None)]
    if "--resume" in args:  # continue from data/skynet/<run>/latest.pt (his trainer: --resume wins over --init)
        sys.argv.append("--resume")
    st.main()


if __name__ == "__main__":
    main()
