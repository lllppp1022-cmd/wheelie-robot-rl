"""Teacher-forced, genuinely recursive and traditional prediction baselines."""
from itertools import product

import numpy as np
import pandas as pd

from .dataset import COL, GROUP_INDEX, load_episodes
from .learning import MODEL_DIR, Predictor, fit, model_folder, simultaneous, windows


def measures(true,pred):
    y=np.asarray(true).ravel()
    e=(np.asarray(pred)-true).ravel()
    if not len(e):
        return dict(samples=0,mae=np.nan,rmse=np.nan,p95=np.nan,max_abs=np.nan,r2=np.nan,nrmse=np.nan,bias=np.nan)
    rmse=float(np.sqrt(np.mean(e**2)))
    variance=float(np.var(y))
    return dict(samples=len(e),mae=float(np.mean(abs(e))),rmse=rmse,p95=float(np.quantile(abs(e),.95)),
                max_abs=float(abs(e).max()),r2=(1-rmse**2/variance) if variance>1e-10 else np.nan,
                nrmse=rmse/24,bias=float(e.mean()))


def predict_trace(model, seq):
    output=[]
    for ids in np.array_split(np.arange(len(seq)),max(1,int(np.ceil(len(seq)/2048)))):
        output.append(model.predict(windows(seq,model.points,model.stride,ids)).reshape(-1,4))
    return np.concatenate(output)


def free_run(model, seq, start_ids, horizons, clipping=True):
    """Rows are independent rollouts. All post-seed target values are overwritten."""
    max_horizon=max(horizons)
    span=(model.points-1)*model.stride
    clocks=start_ids[:,None]+np.arange(-span,max_horizon)[None]
    batch=seq[np.clip(clocks,0,len(seq)-1)].transpose(0,2,1,3).copy()
    batch[:,:,:,0]*=(clocks>=0)[:,None,:]
    batch[:,:,span+1:,1]=0.
    raw=np.empty((len(start_ids),max_horizon,4),dtype=np.float32)
    applied=np.empty_like(raw)
    offsets=np.arange(0,span+1,model.stride)
    for k in range(max_horizon):
        x=batch[:,:,k+offsets,:].reshape(len(start_ids)*4,-1)
        pred=model.predict(x).reshape(-1,4)
        value=np.clip(pred,-24,24) if clipping else pred
        raw[:,k]=pred
        applied[:,k]=value
        if k+1<max_horizon:
            batch[:,:,span+k+1,1]=value
    return raw,applied


def delayed(seq,delay):
    i=np.arange(len(seq))-delay
    return seq[i.clip(0),:,0]*(i>=0)[:,None]


def fopdt(training,kind):
    data=[simultaneous(x,kind) for _,x in training]
    y=np.concatenate([v.ravel() for _,v in data])
    prior=np.concatenate([s[:,:,1].ravel() for s,_ in data])
    best=np.inf
    coefficients=None
    for delay in range(11):
        u=np.concatenate([delayed(s,delay).ravel() for s,_ in data])
        design=np.stack((prior,u),axis=-1).astype(np.float64)
        a,b=np.linalg.lstsq(design,y,rcond=None)[0]
        a=float(np.clip(a,0,.999))
        b=float(np.clip(u @ (y-a*prior)/(u@u+1e-12),0,32*(1-a)))
        error=np.mean((a*prior+b*u-y)**2)
        if error<best:
            best=error
            coefficients={"delay":delay,"a":a,"b":b,"gain":b/(1-a),"training_mse":float(error)}
    return coefficients


def groups(meta, arr, target):
    loaded=arr[:,GROUP_INDEX["contact_state"]].astype(bool)
    command=arr[:,GROUP_INDEX["command"]]
    crossed=np.r_[np.zeros((1,4),dtype=bool),(command[1:]*command[:-1]<0)]
    reversal=np.zeros_like(crossed)
    for k in range(6):
        reversal[k:]|=crossed[:len(crossed)-k]
    change=np.r_[False,np.any(loaded[1:]!=loaded[:-1],axis=1)]
    around=np.zeros(len(arr),dtype=bool)
    for i in np.flatnonzero(change):
        around[max(0,i-2):min(len(arr),i+6)]=True
    group={("scenario",meta["scenario"]):np.ones_like(target,dtype=bool),
           ("speed","low"):abs(target)<1.,
           ("speed","positive"):target>=1.,
           ("speed","negative"):target<=-1.,
           ("event","reversal"):reversal,
           ("event","near_deadzone"):(abs(command)>=.045)&(abs(command)<=.075),
           ("event","contact_change"):np.repeat(around[:,None],4,axis=1),
           ("contact","loaded"):loaded,
           ("contact","unloaded"):~loaded,
           ("time","first_1.74s"):np.broadcast_to((np.arange(len(arr))<87)[:,None],target.shape),
           ("time","zero_command"):np.abs(command)<1e-8}
    for i,key in enumerate(("FL","FR","RL","RR")):
        mask=np.zeros_like(target,dtype=bool)
        mask[:,i]=True
        group["wheel",key]=mask
    return group


def append_scores(rows, title, target, pred, group):
    for (section,key),mask in {("global","all"):np.ones_like(target,dtype=bool),**group}.items():
        if mask.any():
            rows.append({**title,"group":section,"condition":key,"true":target[mask],"pred":pred[mask]})


def aggregate(entries):
    aggregate={}
    for row in entries:
        key=tuple((k,v) for k,v in row.items() if k not in ("true","pred"))
        aggregate.setdefault(key,([],[]))
        aggregate[key][0].append(row["true"])
        aggregate[key][1].append(row["pred"])
    return [{**dict(key),**measures(np.concatenate(vals[0]),np.concatenate(vals[1]))} for key,vals in aggregate.items()]


def evaluate(root,data,output,protocol,*,quick=False):
    output.mkdir(parents=True,exist_ok=True)
    train=load_episodes(data,"train")
    parts=[x for x in ("validation","test","excitation","mechanical","actuator","transition") if (data/f"{x}.npz").exists()]
    split_data={key:load_episodes(data,key) for key in parts}
    horizons=protocol["horizons"]
    pred_rows,horizon_rows,examples,residuals,stability,clipping_rows=[],[],[],[],[],[]
    for kind in MODEL_DIR:
        base=fopdt(train,kind)
        pd.DataFrame([base]).to_csv(output/f"{kind.lower()}_fopdt.csv",index=False)
        models=sorted(p for p in model_folder(root,kind).glob("*.pt") if p.stem.startswith(kind.lower()+"_seed") or "roll" in p.stem)
        for split,eps in split_data.items():
            for meta,arr in eps:
                seq,y=simultaneous(arr,kind)
                typical={"kind":kind,"split":split,"target":"internal_reference" if kind=="B" else "measured_speed"}
                for name,pred in (("persistence",seq[:,:,1]),("ideal_mapping",seq[:,:,0]*24.),
                                  ("fopdt",base["a"]*seq[:,:,1]+base["b"]*delayed(seq,base["delay"]))):
                    append_scores(pred_rows,{**typical,"model":name},y,pred,groups(meta,arr,y))
        for cp in models:
            model=Predictor(cp)
            for split,eps in split_data.items():
                # Free-run was preregistered on validation and all held-out splits.
                roll_counts={}
                for i,(meta,arr) in enumerate(eps):
                    seq,y=simultaneous(arr,kind,model.features)
                    teacher=predict_trace(model,seq)
                    typical={"kind":kind,"split":split,"target":"internal_reference" if kind=="B" else "measured_speed","model":cp.stem}
                    append_scores(pred_rows,typical,y,teacher,groups(meta,arr,y))
                    if kind=="A" and cp.stem=="a_seed42" and split=="test":
                        f=pd.DataFrame({"residual":(y-teacher).ravel(),"force":arr[:,GROUP_INDEX["normal_force"]].ravel(),
                            "torque":arr[:,GROUP_INDEX["wheel_torque"]].ravel(),
                            **{k:np.repeat(arr[:,COL[k]],4) for k in ("pitch","pitch_rate","imu_ax")}})
                        residuals.append(f.assign(scenario=meta["scenario"]))
                    # Bound long-rollout cost while retaining multiple episodes per scenario.
                    scenario=meta["scenario"]
                    used=roll_counts.get(scenario,0)
                    if used>= (4 if split in ("validation","test") else 2):
                        continue
                    roll_counts[scenario]=used+1
                    time_idx=np.arange(0,len(seq),protocol["evaluation_start_stride"])
                    max_step=min(max(horizons),len(seq))
                    hs=[v for v in horizons if v<=max_step]
                    preclamp,clipped=free_run(model,seq,time_idx,hs)
                    raw,_=free_run(model,seq,time_idx,hs,clipping=False)
                    valid_ticks=time_idx[:,None]+np.arange(max(hs))[None]<len(seq)
                    clipping_rows.append({**typical,"scenario":scenario,"samples":int(preclamp[valid_ticks].size),
                                          "clip_fraction":float((abs(preclamp[valid_ticks])>24).mean()),
                                          "unconstrained_abs_peak":float(abs(raw[valid_ticks]).max())})
                    for h in hs:
                        valid=time_idx+h<=len(seq)
                        y_end=y[time_idx[valid]+h-1]
                        if len(y_end):
                            for condition in ("all",scenario):
                                for mode,result in (("unclipped",raw),("clipped",clipped)):
                                    horizon_rows.append({**typical,"horizon":h,"scenario":condition,"limit":mode,
                                                         "true":y_end,"pred":result[valid,h-1]})
                    count=min(len(seq),raw.shape[1])
                    if split=="test" and used==0:
                        trace=pd.DataFrame({"time":arr[:count,0],"target":y[:count,0],"teacher":teacher[:count,0],
                                            "free_raw":raw[0,:count,0],"free_clipped":clipped[0,:count,0],
                                            "command":seq[:count,0,0],"actual_measured":arr[:count,GROUP_INDEX["wheel_speed"]][:,0]})
                        examples.append(trace.assign(model=cp.stem,scenario=scenario,episode=meta["id"]))
                if split=="validation":
                    for u in (0.,.35,-.35):
                        seq=np.zeros((750,4,model.width),dtype=np.float32)
                        seq[:,:,0]=u
                        raw,bounded=free_run(model,seq,np.array([0]),[750])
                        stability.append(dict(kind=kind,model=cp.stem,command=u,final_mean=float(bounded[0,-50:].mean()),
                                              last_second_rms=float(np.sqrt(np.mean(bounded[0,-50:]**2))),
                                              tail_change=float(np.mean(bounded[0,-50:])-np.mean(bounded[0,-100:-50])),
                                              raw_max=float(abs(raw).max()),clip_fraction=float((abs(raw)>24).mean())))
            print(f"prediction {cp.stem}: {len(parts)} splits",flush=True)
    one,horizon=pd.DataFrame(aggregate(pred_rows)),pd.DataFrame(aggregate(horizon_rows))
    one.to_csv(output/"one_step.csv",index=False)
    horizon.to_csv(output/"free_running.csv",index=False)
    pd.DataFrame(stability).to_csv(output/"constant_15s.csv",index=False)
    pd.DataFrame(clipping_rows).to_csv(output/"clip_rates.csv",index=False)
    if examples:
        pd.concat(examples,ignore_index=True).to_csv(output/"representative_traces.csv.gz",index=False)
    if residuals:
        pd.concat(residuals,ignore_index=True).to_csv(output/"residual_load.csv.gz",index=False)
    return one,horizon


def run_ablations(root,data,output,protocol):
    training,validation,test=(load_episodes(data,key) for key in ("train","validation","test"))
    rows=[]
    variants=[("A",1,()),("A",10,()),("A",30,()),("C",30,("pitch",)),
              ("C",30,("pitch","pitch_rate")),("C",30,("imu_ax",)),("C",30,("pitch","pitch_rate","imu_ax"))]
    for j,(kind,points,extras) in enumerate(variants):
        label=f"ablation_{j}"
        path=fit(root,output,kind,training,validation,42,protocol,name=label,points=points,extras=extras,epochs=22,cap=52000)
        net=Predictor(path)
        for split,eps in (("validation",validation),("test",test)):
            y,p=[],[]
            for _,arr in eps:
                seq,target=simultaneous(arr,kind,extras)
                y.append(target)
                p.append(predict_trace(net,seq))
            rows.append(dict(model=label,kind=kind,history=points,features=",".join(extras),split=split,
                             **measures(np.concatenate(y),np.concatenate(p))))
    cap_s=min(sum(len(x) for m,x in training if m["scenario"]==scenario) for scenario in ("air","ground"))
    def matched(eps,scenarios,limit):
        out=[]
        for sc in scenarios:
            count=0
            for e,x in eps:
                if e["scenario"]==sc and count<limit:
                    out.append((e,x))
                    count+=len(x)
        return out
    domain_rows=[]
    for kind,source in product(("A","B"),("air","ground","air+ground")):
        domains=source.split("+")
        subset=matched(training,domains,cap_s//len(domains))
        path=fit(root,output,kind,subset,validation,42,protocol,name=f"domain_{kind}_{source.replace('+','_')}",epochs=16,cap=42000)
        net=Predictor(path)
        for destination in ("air","ground","balance","wheelie","landing"):
            y,p=[],[]
            for e,x in test:
                if e["scenario"]==destination:
                    seq,target=simultaneous(x,kind)
                    y.append(target)
                    p.append(predict_trace(net,seq))
            domain_rows.append(dict(kind=kind,train=source,test=destination,train_ticks=sum(len(x) for _,x in subset),
                                    **measures(np.concatenate(y),np.concatenate(p))))
    pd.DataFrame(rows).to_csv(output/"feature_history_ablation.csv",index=False)
    pd.DataFrame(domain_rows).to_csv(output/"cross_contact_transfer.csv",index=False)
