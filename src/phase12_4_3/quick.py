"""Short PPO smoke test using the frozen V2; keep the formal experiment intact."""
from .common import *
from .ppo import backend,base


def quick(a):
    from .evaluation import policy
    seed=a.seed or 42
    path=V2 if V2.exists() else ROOT/"models/phase12_4_3/actuator/learned_b_v2.pt"
    dst=folder(OUT/"quick")
    if not (dst/"run.json").exists():
        with backend(path):
            base.train((dst,"learned_reference","quick",seed,8192,ready(OLD,"learned_reference",seed),"inherit",8,None,
                   dict(feedback_mode="none",curriculum="ground",capture_seed=seed)))
    return load_config(dst/"run.json")
