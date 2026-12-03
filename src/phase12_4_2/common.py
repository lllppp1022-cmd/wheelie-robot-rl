"""Immutable source routes and study parameters."""
from functools import lru_cache
import subprocess

import pandas as pd

from ..experiments import write_json
from ..model import ROOT, load_config
from ..phase12_3.evaluation import policy_path
from ..phase12_4.evaluation import checkpoint
from ..phase12_4_1.common import BANK, OUT as PREVIOUS, SEEDS, digest, evaluator

CONFIG=ROOT/"configs/phase12_4_2/protocol.yaml"
OUT=ROOT/"results/phase12_4_2"
MODE=("true","learned_reference")


@lru_cache
def cfg():
    return load_config(CONFIG)


def original(mode,seed,tag="best"):
    return checkpoint(ROOT,"S3" if mode=="true" else "S2",seed,tag)


def capture(mode,seed,new=True):
    if not new:
        return policy_path(ROOT,"G2",seed)
    ranking=load_config(PREVIOUS/"capture_evaluation/frozen_selection.json")["validation_group_ranking_winner"]
    return ROOT/next(z["checkpoint"] for z in ranking[mode]["seeds"] if z["seed"]==seed)


def audit(out):
    historical=load_config(PREVIOUS/"freeze_manifest.json")
    files=dict(historical["files"])
    added=["results/phase12_4_1/capture_evaluation/frozen_selection.json",
           "results/phase12_4_1/guard_selection/frozen_guards.json",
           "configs/phase12_4_1/evaluation_protocol.yaml","results/phase12_4_1/gate_c_pilot.json",
           "data/processed/phase12_4_1/trajectories.csv","data/processed/phase12_4_1/states.csv"]
    added.extend(f.relative_to(ROOT).as_posix() for m in MODE for s in SEEDS for f in
                 (capture(m,s),policy_path(ROOT,"G3",s)))
    for key,expected in files.items():
        if digest(ROOT/key)!=expected:
            raise RuntimeError(f"Frozen historical file mismatch: {key}")
    for key in added:
        observed=(ROOT/key).read_bytes()
        prior=subprocess.check_output(["git","show",f"5e4f339:{key}"],cwd=ROOT)
        if observed!=prior and (key.endswith(".zip") or observed.replace(b"\r\n",b"\n")!=prior):
            raise RuntimeError(f"Prior committed evidence mismatch: {key}")
        files[key]=digest(ROOT/key)
    scan=pd.read_csv(PREVIOUS/"handover_diagnostics/candidate_rollouts.csv")
    split=pd.read_csv(PREVIOUS/"dataset_audit/split.csv")
    past=load_config(PREVIOUS/"capture_confirmation/gate_b_replication.json")["tests"]["learned_reference"]
    confirmed=pd.read_csv(PREVIOUS/"coordination_confirmed_capture/summary.csv",dtype={"test_actuator":str})
    matched=pd.read_csv(PREVIOUS/"coordination/summary.csv")
    pilots=[load_config(p) for p in PREVIOUS.glob("swingup*/**/run.json")]
    proof=dict(trajectories=int(split.trajectories.sum()),snapshots=int(split.candidates.sum()),
               scan_branches=len(scan),scan_trajectories=scan.trajectory_id.nunique(),
               C3_confirmed=past["capture10"],G2_confirmed=past["baseline10"],C3_artificial_10=int(past["static_success"]*45),
               C3_native=int(confirmed[(confirmed.combo=="B")&(confirmed.test_actuator=="learned_reference")].success_60.iloc[0]),
               C3_transfer=int(confirmed[(confirmed.combo=="B")&(confirmed.test_actuator=="true")].success_60.iloc[0]),
               true_C2_task=int(matched[(matched.combo=="T-B")&(matched.variant=="common")].success_60.iloc[0]),
               pilot_steps=[x["executed_steps"] for x in pilots],pilot_capture_rollouts=sum(x["rollouts"] for x in pilots),
               pilot_natural_rollouts=sum(x["natural_rollouts"] for x in pilots),
               pilot_max_natural_capture=load_config(PREVIOUS/"gate_c_pilot.json")["any_natural_capture"])
    expect={"trajectories":566,"snapshots":16883,"scan_branches":1222,"scan_trajectories":86,"C3_confirmed":36,
            "G2_confirmed":15,"C3_artificial_10":45,"C3_native":4,"C3_transfer":19,"true_C2_task":52,
            "pilot_steps":[65536]*3,"pilot_capture_rollouts":168,"pilot_natural_rollouts":5,"pilot_max_natural_capture":False}
    if proof!=expect:
        raise RuntimeError(f"Historical evidence mismatch: {proof}")
    status={"parent_commit":"5e4f339","protocol_sha256":digest(CONFIG),"files":files,"verified_history":proof,
            "previous_audit_files":len(historical["files"]),"mechanics":historical["robot_mechanics"],
            "Iyy":historical["Iyy"],"balance_angle":historical["equilibrium_deg"],
            "true_actuator":historical["true_actuator"],"capture_routes":{
            m:{str(s):capture(m,s).relative_to(ROOT).as_posix() for s in SEEDS} for m in MODE}}
    write_json(out/"freeze_manifest.json",status)
    print(f"Phase 12.4.2 frozen audit: {len(files)} verified files; previous results reproduced from raw evidence",flush=True)
    return status
