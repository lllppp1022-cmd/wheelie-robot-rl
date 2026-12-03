"""Compare signed commands on identical diagnostic states using one actual PPO checkpoint."""
import numpy as np
import pandas as pd
import torch

from .common import GOALS, OUT, atomic_csv, evaluator, write_json
from .evaluation import I, evaluate, fixed_trials, save
from .study import jobs_path, read

MAPS={
    "command":dict(zip(GOALS,GOALS)),
    "zero":dict.fromkeys(GOALS,0.),
    "opposite":{g:-g for g in GOALS},
    "permuted":dict(zip(GOALS,(.10,-.20,.20,0.,-.10))),
}


def run(skip=False,configuration=None):
    torch.set_num_threads(1)
    destination=OUT/"goal_response"
    if configuration:
        destination=destination/configuration
    csv=destination/"episodes.csv"
    if skip and csv.is_file():
        return pd.read_csv(csv)
    modes=(configuration,) if configuration else ("goal_development","goal_reduced_noise")
    paths=[p for mode in modes for p in jobs_path(mode)]
    eligible=[p for p in paths if read(p)["observation"]=="VO2"]
    if not eligible:
        return None

    def key(path):
        rates=read(path)["development"]
        return rates["worst_goal"],rates["switch_success"],rates["support"],-rates["rmse"]

    candidate=max(eligible,key=key)
    model=read(candidate)
    checkpoint=candidate.parent/"validation_best.zip"
    selected=evaluator(checkpoint)
    trials=fixed_trials("diagnostic",GOALS,3,"rest",20.)
    lines=[]
    for mode, commands in MAPS.items():
        result=evaluate(trials,"true",2026,actor=selected,obs=model["observation"],profile=model["reward"],
                        source=checkpoint,goal_input=commands.__getitem__ if mode!="command" else None)
        summary,_,arrays,*_=result
        summary.insert(0,"condition_port",mode)
        summary["observed_goal"]=summary.target.map(commands)
        save(destination/"runs"/mode,result)
        for case,row in summary.iterrows():
            trace=arrays[case]
            n=min(50,len(trace))
            past=trace[:n]
            report=row.to_dict()
            report.update(actor_command_initial=float(trace[0,I["raw_action"]]),
                          mean_reference_first_s=float(past[:,I["reference"]].mean()),
                          pitch_change_first_s=float(past[-1,I["pitch_deg"]]-past[0,I["pitch_deg"]]),
                          acceleration_first_s=(float(past[-1,I["speed"]])-trials[case].start.speed)/(n*.02),
                          first_second_completed=n==50)
            lines.append(report)
        print("Goal input",mode,int(summary.passed.sum()),"/",len(summary),flush=True)
    episodes=pd.DataFrame(lines)
    report=episodes.groupby(["condition_port","target","observed_goal"]).agg(
        episodes=("case","size"),supported=("complete","sum"),passed=("passed","sum"),
        initial_action=("actor_command_initial","mean"),reference=("mean_reference_first_s","mean"),
        acceleration=("acceleration_first_s","mean"),pitch=("pitch_change_first_s","mean"),
        speed=("last_speed","mean"),signed_bias=("last_bias","mean")).reset_index()
    atomic_csv(episodes,csv)
    atomic_csv(report,destination/"summary.csv")
    fit={}
    for mode,group in report.groupby("condition_port"):
        finite=group.dropna(subset=["speed"])
        if len(finite)>=3:
            gain,offset=np.polyfit(finite.target,finite.speed,1)
            fit[mode]=dict(gain=float(gain),offset_m_s=float(offset),
                           monotonic=bool((np.diff(finite.speed)>=0).all()))
    write_json(destination/"candidate.json",dict(path=str(candidate),actor=checkpoint.name,sha=model["weights_sha256"],
               role="development goal input diagnostic",configuration=model["mode"],seed=model["seed"],
               init=model["initialization"],log_std=model["log_std"],group=model["group"],fit=fit))
    return episodes


if __name__=="__main__":
    run(skip=True)
