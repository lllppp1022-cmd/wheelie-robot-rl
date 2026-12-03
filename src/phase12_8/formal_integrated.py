"""Three registered continuations of the final forward-skill checkpoint."""
from itertools import product
import pandas as pd

from .core import OUT,selected,read,write_json,digest
from .mission import mission,LONG,ASYM
from .evaluate import save_csv
from .train import train

def evaluate(fixed=False):
    folder="formal_integrated_fixed" if fixed else "formal_integrated"
    root=OUT/folder
    lock=root/"registration.json"
    pilot=OUT/"turn_mission_dev"/"episodes.csv"
    if not pilot.exists():
        raise ValueError("Complete the integrated development selection before formal registration")
    protocol=dict(forward_origin=digest(selected("Single")),landing=digest(selected("SL-P4")),
                  turning=digest(selected("Turn").parent/"131072.zip"),seeds=[42,73,2026],
                  budget=131072,test_starts=list(range(1000,1020)),
                  tasks=["long","asym","terrain_turn"],turning_policy="Turn-Mirrored")
    if fixed:protocol["selection"]="fixed final 131072 checkpoint"
    if lock.exists() and read(lock)!=protocol:raise ValueError("Integrated protocol changed after registration")
    write_json(lock,protocol)
    table=root/"episodes.csv"
    rows=pd.read_csv(table).to_dict("records") if table.exists() else []
    completed={(int(r["seed"]),r["task"],int(r["rep"])) for r in rows}
    for seed in protocol["seeds"]:
        train("Single",protocol["budget"],seed,source=selected("Single"),resume=True)
        ck=selected("Single",seed)
        run=read(ck.parent/"run.json")
        best=max(run["validation"],key=lambda point:point["score"])["step"]
        if fixed:ck=ck.parent/"131072.zip"
        for (label,case,turn),i in product((("long",LONG,False),("asym",ASYM,False),("terrain_turn",ASYM,True)),protocol["test_starts"]):
            if (seed,label,i) in completed:continue
            rows.append(mission("SP8-Final",case,i,seed,turning=turn,turn_mode=protocol["turning_policy"],turn_seed=1281,
                  travel_path=ck,landing_path=selected("SL-P4"),
                  save=f"{folder}_{seed}_{label}" if i==1000 else None)|dict(task=label,evaluation_checkpoint_steps=131072 if fixed else best))
            save_csv(folder,rows)
