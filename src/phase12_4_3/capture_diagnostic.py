"""Frozen capture actors evaluated independently from matching physical starts."""
from itertools import product

from ..phase12_3.environment import EQ
from ..phase12_4.plant import Start
from ..phase12_4_1.capture import evaluate
from .common import *
from .ppo import backend


def cell(job):
    group,domain,seed=job
    path={"V1":V1,"V2":V2,"true":None}[domain]
    mode="learned_reference" if path else "true"
    actor=evaluator(capture("learned_reference" if group=="C3" else "true",seed))
    rng=np.random.default_rng(12431134)
    starts=[Start(float(np.degrees(EQ)+p),float(w),float(v)) for p,w,v in
            rng.uniform([-2.6,-.24,-.16],[2.6,.24,.16],(10,3))]
    with backend(path):
        result,traces,_=evaluate(actor,mode,starts,60.)
    out=folder(OUT/"frozen_policy"/"isolated_capture")
    np.savez_compressed(out/f"{group}_{domain}_{seed}.npz",**{f"case_{i}":row for i,row in enumerate(traces)})
    return [dict(group=group,domain=domain,seed=seed,case=i,**asdict(start),**r) for i,(start,r) in enumerate(zip(starts,result))]


def isolated(execute):
    rows=execute(cell,list(product(("C3","True_C2"),("V1","V2","true"),SEEDS)))
    base=folder(OUT/"frozen_policy"/"isolated_capture")
    d=pd.DataFrame([r for x in rows for r in x])
    d.to_csv(base/"episodes.csv",index=False)
    group=d.groupby(["group","domain"])
    g=group[["success_10","success_60","strict_60","low_speed_10"]].sum()
    g["episodes"]=group.size()
    g.to_csv(base/"summary.csv")
