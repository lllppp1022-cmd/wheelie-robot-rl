"""Formal comparison matrix and disturbance/space studies after checkpoint lock."""
from itertools import product

from .common import *
from .evaluation import evaluation_job,summarize,LOG


def jobs(dest,groups,domains,tasks,seeds=SEEDS,subset="test",labels=("nominal",),layout="planar",n=None,seconds=60.):
    return [(dest,g,d,s,t,subset,label,layout,n,seconds) for g,d,s,t,label in product(groups,domains,seeds,tasks,labels)]


def matrix(execute):
    dest="transfer"
    sets=jobs(dest,("LZ1","LZ2","TZ","Z0"),("V1","V2","true"),"ABC")
    sets+=jobs(dest,("Z6",),("V1","V2","true"),"ABC")
    sets+=jobs(dest,("Z1",),("V1","V2","true"),"C",(42,))
    sets+=jobs(dest,("B0",),("true",),"C",(42,))+jobs(dest,("Traditional",),("true",),"AB",(42,))
    sets+=jobs(dest,("TZ","LZ1","LZ2"),("true",),"C",labels=("sensor",))
    execute(evaluation_job,sets)
    return summarize(dest)


def full_task(execute):
    dest="full_task"
    execute(evaluation_job,jobs(dest,("A00","A01","A10","A11"),("true",),"ABC"))
    return summarize(dest)


def mechanism():
    out=folder(OUT/"mechanism")
    raw=pd.read_csv(OUT/"transfer/episodes.csv",dtype={"domain":str})
    x=raw[(raw.domain=="true")&(raw.condition=="nominal")].copy()
    _, drive, a=nominal()
    x["initial_bin"]=x.start_speed.round(2)
    cols=["brake","success_60","low_60","high_60","brake_time","brake_distance","max_pitch","max_rate",
          "pos_work","neg_work","net_distance","travel","deadzone_fraction","slew","zero_crossings"]
    x.groupby(["task","group","initial_bin"])[cols].median().to_csv(out/"mechanism_by_velocity.csv")
    x.groupby(["task","group","behavior"]).size().rename("episodes").to_csv(out/"failed_modes.csv")
    x.to_csv(out/"episodes.csv",index=False)
    summary=pd.read_csv(OUT/"full_task/episodes.csv")
    cells=[]
    for t,b in summary.groupby("task"):
        for key in ("low_60","high_60","success_60","v_rms","brake_time","brake_distance"):
            cell=b.groupby("group")[key].mean()
            q00,q01,q10,q11=[cell[k] for k in ("A00","A01","A10","A11")]
            cells.append(dict(task=t,metric=key,A00=q00,A01=q01,A10=q10,A11=q11,
                observation=q10-q00,reward=q01-q00,combined=q11-q00,interaction=q11-q10-q01+q00))
    df=pd.DataFrame(cells)
    df.to_csv(out/"factorial_contributions.csv",index=False)


def disturbances(execute):
    dest="robustness"
    labels=("push10_0.1","push-10_0.1","push20_0.2","push-20_0.2","push30_0.3","push-30_0.3",
            "delay40","delay80","delay100","delay120","dz0.03","dz0.09","dz0.12","mass18","mass22","mu0.70","mu1.00",
            "com-0.005","com0.005")
    options=jobs(dest,("TZ","LZ2","Z0"),("true",),"A",subset="disturbance",labels=labels,n=2)
    options+=jobs(dest,("TZ","LZ2"),("true",),"C",subset="disturbance",
                  labels=("push20_0.2","push-20_0.2","delay80","delay120","dz0.09","mass22","mu0.70"),n=3)
    options+=jobs(dest,("LZ1",),("true",),"A",subset="disturbance",
                  labels=("push20_0.2","push-20_0.2","delay80","delay120","dz0.09","mass22"),n=2)
    options+=jobs(dest,("LZ1",),("true",),"C",subset="disturbance",
                  labels=("push20_0.2","push-20_0.2","delay80","delay120"),n=3)
    options+=jobs(dest,("A01",),("true",),"C",subset="disturbance",
                  labels=("push20_0.2","push-20_0.2","delay80","delay120","dz0.09"),n=2)
    options+=jobs(dest,("Traditional",),("true",),"A",(42,),subset="disturbance",labels=labels,n=2)
    execute(evaluation_job,options)
    raw=summarize(dest)
    failure=np.select([~raw.handover,~raw.success_10,~raw.success_60,~raw.brake,~raw.low_60],
                      ["prefix_or_guard","capture","long_balance","braking","zero_maintenance"],default="qualified")
    raw.assign(stage=failure).groupby(["group","task","condition","stage"]).size().rename("trials").to_csv(OUT/dest/"failure_stages.csv")


def spatial(execute):
    dest="spatial"
    options=jobs(dest,("TZ","LZ1","LZ2","Z0","A01"),("true",),"C",subset="test",layout="3d",n=10)
    options+=jobs(dest,("TZ","LZ1","LZ2"),("true",),"C",subset="test",layout="3d",n=3,labels=("roll","split","push20_0.2"))
    options+=jobs(dest,("TZ","LZ2"),("true",),"B",subset="disturbance",layout="3d",n=None,labels=("nominal",))
    execute(evaluation_job,options)
    return summarize(dest)


def study(stage,a,execute):
    if stage=="transfer":return matrix(execute)
    if stage=="full-task":return full_task(execute)
    if stage=="braking-analysis":return mechanism()
    if stage=="disturbance":return disturbances(execute)
    if stage=="spatial":return spatial(execute)
    raise ValueError(stage)
