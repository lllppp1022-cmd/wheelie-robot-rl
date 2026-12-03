"""Follow-up spatial balance using the identical frozen candidate and plant controller."""
import pandas as pd

from ..model import load_config
from .closed_loop import FROZEN, case_specs, get_checkpoints, trial


def compare_spatial(root,out,protocol,manifest):
    out.mkdir(parents=True,exist_ok=True)
    p=load_config(FROZEN)
    checkpoints=get_checkpoints(root,manifest["checkpoints"])
    mode=manifest["recommended_mode"]
    trials=[]
    starts=case_specs(p,protocol["balance_initial_cases"])
    for trial_cfg in starts:
        for backend in ("true",mode):
            _,_,metrics=trial(out/"spatial_balance_trials","balance",backend,checkpoints,
                              initial=trial_cfg["initial"],case=trial_cfg["case"],duration=10.4,variant="3d",
                              disturbance=trial_cfg["disturbance"],short_log=True)
            trials.append(metrics)
    pd.DataFrame(trials).to_csv(out/"balance_initial_conditions_3d.csv",index=False)
    return trials
