"""Optional deployment probes, separate from the frozen formal test outputs."""
from pathlib import Path

from ..phase12_4_4.common import evaluator
from .common import MODELS, OUTPUT, Z_STAR, digest, split_cases
from .control import FULL_WINDOWS, fixed, full, switching
from .evaluation import Trial, run_trials, save_trials


def evaluate_custom(stage, args):
    path = Path(args.checkpoint) if args.checkpoint else MODELS / "GT-True/2026/validation_best.zip"
    if not path.exists():
        path = Z_STAR if not args.checkpoint else path
    actor = evaluator(path)
    dimensions = actor.observation_space.shape[0]
    observation = args.observation_mode or {32:"O0",33:"OG1",34:"OG2"}[dimensions]
    target = 0. if args.target_velocity is None else args.target_velocity
    profile = args.command_profile or "fixed"
    mirror = -1 if profile == "mirror" else 1
    task = "D" if profile in ("full","mirror") else "C" if profile in ("step","ramp") else "B"
    command = full(mirror) if task == "D" else switching(0., target, True, profile == "ramp") if task == "C" else fixed(target)
    windows = (tuple((a,b,mirror*g) for a,b,g in FULL_WINDOWS) if task == "D" else
               ((9,14,target),(16,22,0.)) if task == "C" else ((0,60,target),))
    ground = task == "D" or stage in ("full-task","zero-regression","spatial")
    case = split_cases("development","ground" if ground else "static",1)[0]
    trial = Trial(case,command,windows,task,profile,22. if task == "C" else 60.,ground)
    domain = args.actuator or "true"
    layout = "3d" if stage == "spatial" else "planar"
    rows, windows, arrays, prefixes, _, _ = run_trials(actor, observation, domain, args.seed or 2026, [trial],
                                                      layout=layout, swing_seed=args.swingup_seed)
    key = OUTPUT / "custom" / f"{path.stem}_{digest(path)[:10]}_{domain}_{layout}_{profile}_{target:+.2f}"
    save_trials(key, rows, windows, arrays, prefixes)
    print(rows[["reason","finished","tracked","terminal_tracking_rmse"]].to_string(index=False),flush=True)
