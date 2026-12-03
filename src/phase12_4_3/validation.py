"""Independent predictive metrics, historical reproduction, and hardware timings."""
from time import perf_counter
from itertools import product

from ..phase12_2.learning import Predictor
from ..phase12_2.prediction import free_run,predict_trace
from ..phase12_4.plant import Start, make_plant, swing_step
from ..phase12_4_2.model_audit import audit_job
from .common import *
from .ident import H, model_paths, WEIGHTS
from .data import COLUMNS


def reproduce(execute):
    # Integrate both backends afresh on all original audit starts and commands.
    from ..phase12_4_2.model_audit import matched
    root=folder(OUT/"freeze")
    rows=[]
    old=OLD/"model_audit"
    entries=pd.read_csv(old/"contact_event_errors.csv")
    model=Predictor(V1)
    for r in entries.itertuples():
        a=pd.read_csv(old/"signals"/(r.trace+"_true.csv"))
        s=Start(pitch_deg=r.pitch_deg,rate=r.rate,speed=r.speed)
        u=a.command_0.values
        truth=matched("true",s,u,get_guard(PREVIOUS),243000)
        v=matched("learned_reference",s,u,get_guard(PREVIOUS),243000)
        seen=np.max(np.abs(truth.ref_0-a.ref_0))
        assert seen<1e-5
        seq=np.stack([truth[[f"{k}_{i}" for i in range(4)]].values for k in ("command","pre_ref")],axis=-1)
        ref=truth[[f"ref_{i}" for i in range(4)]].values
        starts=np.arange(0,len(a),5)
        _,y=free_run(model,seq,starts,H)
        teacher=predict_trace(model,seq)
        for h in H:
            good=starts+h<=len(a);ticks=starts[good]+h-1
            if len(ticks):
                rows.append(dict(id=r.trace,h=h,teacher=np.sqrt(np.mean((np.clip(teacher[ticks],-24,24)-ref[ticks])**2)),
                    recursive=np.sqrt(np.mean((y[good,h-1]-ref[ticks])**2)),physical=np.sqrt(np.mean((v.ref_0.to_numpy()[ticks]-ref[ticks,0])**2))))
    d=pd.DataFrame(rows);d.to_csv(root/"v1_reproduction.csv",index=False)
    print(d.groupby("h")[["teacher","recursive","physical"]].median().round(3))


def stats():
    root=folder(OUT/"actuator_ablation")
    d=pd.concat([pd.read_csv(p) for p in (OUT/"prediction_validation/test").glob("*.csv")])
    d["group"]=d.model.str.split("_").str[0]
    d.groupby(["model","subset","h","method"])[["rmse","mae","bias","max_abs","p95","clipped_fraction"]].median().to_csv(root/"by_subset.csv")
    data=[]
    for subset,df in (("dynamic",d[d.subset!="A"]),("original",d[d.subset=="A"])):
        a=df[df.method=="free"].groupby(["group","model","h"]).rmse.median().groupby(["group","h"]).mean().unstack("group")
        for h,v in a.iterrows():
            data.append(dict(subset=subset,h=h,**v.to_dict(),data=v.M00-v.M10,rollout=v.M00-v.M01,combined=v.M00-v.M11,
                interaction=v.M10+v.M01-v.M00-v.M11))
    phys=pd.read_csv(OUT/"closed_loop/test.csv")
    for phase,col in (("E5","ref_0"),("E4","pitch")):
        df=phys[(phys.phase==phase)&(~phys.model.isin(["True","Ideal"]))].copy()
        df["group"]=df.model.str.split("_").str[0]
        v=df.groupby(["group","model"])[col].median().groupby("group").mean()
        data.append(dict(subset=phase,h=0,**v.to_dict(),data=v.M00-v.M10,rollout=v.M00-v.M01,combined=v.M00-v.M11,
                         interaction=v.M10+v.M01-v.M00-v.M11))
    pd.DataFrame(data).to_csv(root/"factorial.csv",index=False)
    events=[]
    for f in (OUT/"closed_loop/test").glob("*.npz"):
        token=f.stem.index("_D")
        name=f.stem[:token];id=f.stem[token+1:]
        with np.load(f) as z,np.load(DATA/"raw"/(id+".npz")) as target:
            a,b=[pd.DataFrame(q["rows"],columns=COLUMNS) for q in (target,z)]
        u=a.command_0.to_numpy()
        for k in np.flatnonzero(u[1:]*u[:-1]<-.04)+1:
            sign=np.sign(u[k])
            ia,ib=[np.flatnonzero(v.ref_0.to_numpy()[k:k+15]*sign>.25) for v in (a,b)]
            events.append(dict(model=name,id=id,tick=k,truth_cross=bool(len(ia)),model_cross=bool(len(ib)),
                difference_s=(ib[0]-ia[0])*.02 if len(ia) and len(ib) else np.nan,
                response_rmse=np.sqrt(np.mean((b.ref_0.iloc[k:k+15]-a.ref_0.iloc[k:k+15])**2))))
    pd.DataFrame(events).to_csv(OUT/"closed_loop/reversals.csv",index=False)


def benchmark():
    from .ppo import backend
    from ..phase12_4_1.coordination import play
    from .evaluation import policy
    from ..phase12_3.media import Replay
    root=folder(OUT/"benchmarks")
    rows=[]
    for name,path in (("V1",V1),("V2",V2),("True",None)):
        with backend(path):
            if path:
                model=Predictor(path);x=np.zeros((4,60),dtype="f")
                t=perf_counter()
                for _ in range(2000):model.predict(x)
                rows.append(dict(backend=name,task="inference",count=2000,seconds=perf_counter()-t))
            for n in (1,8):
                plants=[make_plant("true" if path is None else "learned_reference","planar",Start(),seed=i) for i in range(n)]
                t=perf_counter()
                for k in range(150):
                    for p in plants:swing_step(p,.1*np.sin(k/11))
                rows.append(dict(backend=name,task=f"{n}_envs",count=150*n,seconds=perf_counter()-t))
            t=perf_counter()
            stats,tracks,_=play("true" if path is None else "learned_reference",ground_cases(243423,4,.041),evaluator(policy("P0",42)),
                evaluator(capture("learned_reference",42)),get_guard(PREVIOUS),duration=2.)
            rows.append(dict(backend=name,task="swing_plus_2s_capture",count=sum(len(tr)-1 for tr in tracks),seconds=perf_counter()-t))
    pd.DataFrame(rows).to_csv(root/"throughput.csv",index=False)


if __name__=="__main__":
    reproduce(None);stats();benchmark()
