"""Select the final steering candidate from development-only commands."""
import numpy as np
from .core import OUT, selected,read,write_json,digest
from .evaluate import trajectory

def turn_policy(seed=1281):
    path=OUT/"systems"/"turn_selection.json"
    names=("Turn","Turn-Symmetric")
    roster={n:digest(selected(n,seed)) for n in names if selected(n,seed).exists()}
    if path.exists():
        obj=read(path)
        if roster!=obj["sha256"]:raise ValueError("Turn selection inputs differ from the published candidate roster")
        return obj["selected"]
    scores={}
    for n in roster:
        rows=[trajectory(n,selected(n,seed),128511+i,heading=np.radians(g),yaw_rate=np.sign(g)*.24,ticks=650)
              for g in (-30,-25,25,30) for i in range(2)]
        scores[n]=float(np.mean([float(x["heading_pass"])*2+x["strict_fraction"]-x["yaw_rmse"] for x in rows]))
    best=max(scores,key=scores.get)
    write_json(path,dict(sha256=roster,development_scores=scores,selected=best,development_seed=128511))
    return best
