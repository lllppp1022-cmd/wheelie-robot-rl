"""Complete metadata and preserve compact prefix trajectories from each registered case."""
from dataclasses import replace

from .common import *
from .evaluation import conditions,initial_state,series,LOG
from .study import jobs
from ..phase12_4_1.guards import get_guard


def enrich(job):
    file=Path(job)
    d=pd.read_csv(file,dtype={"domain":str})
    r=d.iloc[0]
    group,domain,seed,task,label,layout=(r[n] for n in ("group","domain","seed","task","condition","layout"))
    seed=int(seed)
    fields={"actor_sha256":digest(actor_path(group,seed)) if group not in ("B0","Traditional") else "independent_feedback",
            "swing_sha256":digest(actor_path("P2",seed)) if task=="C" and group!="B0" else "fixed_or_not_required",
            "actuator_sha256":digest(DOMAINS[domain]) if DOMAINS[domain] else domain}
    add=any(k not in d for k in fields)
    if add:
        d=d.assign(**fields)
        d.to_csv(file,index=False)
    if task!="C":return
    trace=file.with_suffix(".npz")
    with np.load(trace) as z:
        if "swing_0" in z:return
        retain={k:z[k] for k in z.files}
    # Early runs omitted swing-side samples. Re-integrate their identical frozen
    # prefixes, and verify the original terminal tick before attaching new logs.
    subset=next(p for p in SPLITS if f"_C_{p}_" in file.stem)
    selected=cases(subset,"C")
    opts=conditions(label)
    if label=="split":opts["split_friction"]=[.83,.96,.83,.96]
    rule=get_guard(PREVIOUS,"sensor" if label=="sensor" else "common")
    with backend(DOMAINS[domain]):
        for ep in d.itertuples():
            s=selected[ep.case]
            if label=="roll":s=replace(s,roll_deg=.10)
            prefix=[]
            def recorder(p,skill,v):
                prefix.append(series(p,v))
            _,_,_,ticks,status=initial_state(domain,s,seed,task,rule,opts,layout,group,recorder)
            assert ticks==ep.prefix_ticks and bool(status=="handover")==ep.handover
            retain[f"swing_{ep.case}"]=np.array(prefix,dtype=np.float32).reshape(-1,len(LOG))
    tmp=trace.with_name(trace.stem+"_writing.npz")
    np.savez_compressed(tmp,**retain)
    tmp.replace(trace)


def finish():
    from .evaluation import summarize
    from run_phase12_4_4 import parallel
    names=["historical_reproduction","physics","transfer","full_task","robustness","spatial","actuator_interventions"]
    paths=[str(f) for name in names for f in (OUT/name/"runs").glob("*.csv")]
    parallel(enrich,paths,3)
    for n in names:summarize(n)


if __name__=="__main__":
    finish()
