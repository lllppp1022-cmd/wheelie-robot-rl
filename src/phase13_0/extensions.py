"""Release-equivalent historical regression and explicit known-approach terrain protocol."""
import pandas as pd
import torch
from .policy_registry import ROOT,OUT,read,write_json
from .evaluation import csv,trial

def known_approach():
    torch.set_num_threads(1)
    reg=read(ROOT/"FINAL_POLICY_REGISTRY.json")
    task="terrain_turn_staged"
    sequence=("swing","left","right","terrain","landing")
    file=OUT/"staged_evaluation.csv"
    data=pd.read_csv(file).to_dict("records") if file.exists() else []
    write_json(OUT/"staged_protocol.json",dict(task=task,sequence=sequence,terrain="Asymmetric with approach",
        obstacle_start_m=3.95,obstacle_finish_m=7.45,development_reps=[0,1,2],release_reps=list(range(10,30)),
        entry="turn in known flat approach before terrain traversal"))
    count={int(a["rep"]) for a in data}
    for i in range(10,30):
        if i in count:continue
        save=i==10 or not any(a["strict"] for a in data)
        data.append(trial(task,"Asymmetric with approach",sequence,i,reg,save=save))
        csv("staged_evaluation.csv",data)

def compare_landing_and_sp8():
    torch.set_num_threads(1)
    reg=read(ROOT/"FINAL_POLICY_REGISTRY.json")
    rows=[]
    for name,choice in (("landing_default_comparison",reg["default"]["landing"]),("landing_frozen_comparison","SP-Landing")):
        for i in range(5):
            rows.append(trial(name,"Flat",("swing","forward","brake","landing"),i,reg,i==0,extras={"landing":choice})|dict(policy=choice))
    csv("landing_comparison.csv",rows)
    from ..phase12_8.mission import mission
    rows=[]
    for i in range(3):
        d=mission("SP8-Final",None,rep=20+i,turning=True)
        rows.append(dict(system="Phase 12.8 SP8-Final",rep=i,passed=d["strict_pass"],duration=d["duration"]))
    csv("sp8_regression.csv",rows)
