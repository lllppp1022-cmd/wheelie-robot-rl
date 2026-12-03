"""Same-initialization, same-update factorial identification and paired validation."""
from copy import deepcopy
from functools import lru_cache
from shutil import copyfile
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from ..phase12_2.learning import Predictor, windows, make_blocks, network, norm
from ..phase12_2.prediction import free_run, measures, predict_trace
from ..phase12_4_2.model_audit import matched, COLUMNS
from ..phase12_4.plant import Start
from .common import *
from .data import sequences
from .ppo import backend

GROUPS=("M00","M10","M01","M11")
H=(1,5,10,25,50,100)
WEIGHTS=MODELS/"actuator"
DEVICE="cuda" if torch.cuda.is_available() else "cpu"


def coverage():
    train=sequences("train")
    seen=sequences("test")[0:]
    test=[i for i in seen if i[3]!="A"]
    def features(rows,step):
        return np.concatenate([windows(x,30,3,np.arange(0,len(x),step)).reshape(-1,4,60)[:,0] for _,x,_,_ in rows])
    probes=features(test,5)
    original=features([i for i in train if i[3]=="A"],3)
    mean,scale=original.mean(0),np.maximum(original.std(0),.001)
    rows=[]
    for group,bank in (("original",original),("expanded",features(train,3))):
        distance=cKDTree((bank-mean)/scale).query((probes-mean)/scale,workers=2)[0]
        for k,name in ((-2,"command"),(-1,"reference_pre")):
            lo,hi=np.quantile(bank[:,k],[.01,.99])
            rows.append(dict(training=group,feature=name,p01=lo,p99=hi,tail_fraction=np.mean((probes[:,k]<lo)|(probes[:,k]>hi)),median_nn=np.median(distance)))
    table=pd.DataFrame(rows)
    table.to_csv(DATA/"coverage_summary.csv",index=False)
    idx=pd.read_csv(DATA/"trajectory_index.csv")
    assert idx.seed.is_unique and len(idx)==600 and set(idx.groupby("split").size())=={420,90}
    extra=[]
    for r in idx.itertuples():
        with np.load(DATA/"raw"/(r.trajectory_id+".npz")) as f:
            a=pd.DataFrame(f["rows"],columns=COLUMNS)
            u=a.command_0.to_numpy()
            flips=np.flatnonzero(u[1:]*u[:-1]<0)
            sat=np.diff(np.r_[0,abs(u)>.9,0].astype(int))
            lens=np.flatnonzero(sat==-1)-np.flatnonzero(sat==1)
            extra.append(dict(id=r.trajectory_id,split=r.split,source=r.source_type,du_rms=np.sqrt(np.mean(np.diff(u)**2)),
                reversal_interval_s=np.median(np.diff(flips))*.02 if len(flips)>1 else np.nan,
                max_saturation_s=lens.max()*.02 if lens.size else 0,front_only=np.mean((a.front==1)&(a.rear==0)),
                pitch_wheel_cov=np.cov(a.pitch,a.wheel_0)[0,1],high_reversing_fraction=np.mean((abs(u[1:])>.75)&(abs(np.diff(u))>1))))
    pd.DataFrame(extra).to_csv(DATA/"coverage_by_trajectory.csv",index=False)
    report("DATASET_AUDIT",f"""# 独立任务数据与覆盖

新增 {len(idx)} 条、{idx.rows.sum():,} 个 50 Hz 物理采样。训练、验证、测试分别为 420、90、90 条；每个源类独立分配。其中 Test-C 使用训练未见的独立轨迹生成种子。Test-A 另沿用原始完整轨迹测试划分。D9/D10 另存 {idx.aux_ticks.sum():,} 个 500 Hz 接触子步。命令与合法先前参考为仅有输入，标签为 True 内部参考轮速。本机各轨迹累计采集工时 {idx.elapsed_s.sum():.1f} 秒。

同一测试集上的 60 维标准化历史最近邻距离中位数，原数据 {rows[0]['median_nn']:.3f}，扩展后 {rows[-1]['median_nn']:.3f}。标准化尺度固定在原训练集。覆盖表另列命令及参考的 1–99% 边缘越界比例，逐轨迹记录换向、饱和与接触分布。
""")
    print(table.to_string(index=False),flush=True)


def tensors(a,device=DEVICE):
    return torch.as_tensor(a,dtype=torch.float32,device=device)


def recurrent(model,batch,stats):
    b,y=(tensors(t) for t in batch)
    history=b.reshape(-1,b.shape[2],2)
    target=y.reshape(-1,y.shape[-1])
    # The measured reference channel ends at the seed; following values come solely from the network.
    refs=history[:,:88,1]
    commands=history[:,:,0]
    predictions=[]
    for k in range(target.shape[1]):
        x=torch.stack((commands[:,k:k+88:3],refs[:,k:k+88:3]),dim=-1).flatten(1)
        q=model((x-stats[0])/stats[1])[:,0]
        physical=q*stats[3]+stats[2]
        predictions.append(physical)
        refs=torch.cat((refs,physical[:,None]),dim=1)
    return ((torch.stack(predictions,dim=1)-target)/stats[3]).square().mean()


@lru_cache(maxsize=1)
def bank(split,expanded):
    rows=sequences(split,expanded)
    x=np.concatenate([windows(seq,30,3) for _,seq,y,_ in rows])
    y=np.concatenate([y.reshape(-1,1) for _,seq,y,_ in rows])
    return rows,x,y


def fit(group,seed):
    dest=folder(WEIGHTS/group)/f"{seed}.pt"
    log=folder(OUT/"actuator_training")/f"{group}_{seed}.csv"
    if dest.exists() and log.exists():
        return
    t=perf_counter()
    torch.set_num_threads(1)
    expanded=group[1]=="1"
    long=group[2]=="1"
    seq,x,y=bank("train",expanded)
    src=ROOT/f"models/phase12_2/reference/b_seed{seed}.pt"
    base=torch.load(src,map_location="cpu",weights_only=True)
    original=base["norms"]
    norms=norm(x,y) if expanded else original
    stats=[tensors(norms[k]) for k in ("x_mean","x_scale","y_mean","y_scale")]
    sx=(tensors(x)-stats[0])/stats[1]
    sy=(tensors(y)-stats[2])/stats[3]
    torch.manual_seed(seed)
    model=network(60).to(DEVICE)
    model.load_state_dict(base["state"])
    if expanded:
        # Preserve the exact initial physical function across the change of basis.
        with torch.no_grad():
            oldx,oldscale,oldy,oldys=[tensors(original[k]) for k in ("x_mean","x_scale","y_mean","y_scale")]
            model[0].bias.add_(model[0].weight@((stats[0]-oldx)/oldscale))
            model[0].weight.mul_(stats[1]/oldscale)
            model[-1].weight.mul_(oldys/stats[3])
            model[-1].bias.copy_((model[-1].bias*oldys+oldy-stats[2])/stats[3])
    opt=torch.optim.Adam(model.parameters(),lr=.0003)
    seqs=[(s,y) for _,s,y,_ in seq if len(s)>=50]
    val=[(s,y) for _,s,y,_ in sequences("validation") if len(s)>=100]
    vb=make_blocks(val,100,30,3,np.random.default_rng(243003),40)
    gen=torch.Generator().manual_seed(seed+99)
    rng=np.random.default_rng(seed+159)
    rows=[]
    best=float("inf")
    for epoch in range(12):
        ids=torch.randperm(len(x),generator=gen)[:42000]
        for ix in ids.split(4096):
            ix=ix.to(DEVICE)
            loss=(model(sx[ix])-sy[ix]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        h=10 if not long or epoch<3 else 25 if epoch<7 else 50
        for i in range(24):
            loss=recurrent(model,make_blocks(seqs,h,30,3,rng,40),stats)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        with torch.no_grad():
            score=float(recurrent(model,vb,stats).sqrt()*stats[3])
        rows.append(dict(epoch=epoch+1,updates=(epoch+1)*35,horizon=h,validation_free_100_rmse=score,
                         elapsed=perf_counter()-t,effective_single_passes=(epoch+1)*42000/len(x)))
        if score<best:
            best=score
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    config={**base["config"],"seed":seed,"group":group,"rollout_loss_steps":h,"selection_score":best,
            "train_rows":len(x),"initial":digest(src),"epochs":12,"updates":420,"expanded":expanded,
            "selection":"common 100-step validation free loss","initialization":"same physical network, train-only standardized"}
    torch.save(dict(state=state,config=config,norms={k:np.asarray(v).tolist() for k,v in norms.items()}),dest)
    pd.DataFrame(rows).to_csv(log,index=False)
    print(group,seed,best,rows[-1]["elapsed"],flush=True)


def physical(job):
    path,name,split,row=job
    r=load_config(DATA/"raw"/(row+".json"))
    with np.load(DATA/"raw"/(row+".npz")) as z:
        target=pd.DataFrame(z["rows"],columns=COLUMNS)
        commands=z["command"]
    mode="ideal" if name=="Ideal" else "true" if name=="True" else "learned_reference"
    with backend(path):
        test=matched(mode,Start(**r["start"]),commands,get_guard(PREVIOUS),r["seed"],r["switch_s"])
    folder_=folder(OUT/"closed_loop"/split)
    np.savez_compressed(folder_/(name+"_"+row+".npz"),columns=np.array(COLUMNS),rows=test.to_numpy(dtype=np.float32))
    def rms(a):
        return float(np.sqrt(np.mean(np.square(a))))
    phases=target.phase.to_numpy()
    div=(target.front!=test.front)|(target.rear!=test.rear)
    divs=np.flatnonzero(div)
    first=divs[0] if len(divs) else len(test)
    events={"lift":lambda a:(a.front>0)&(a.rear==0)&(a.gap>=.002),"unload":lambda a:a.unload>0,
            "candidate":lambda a:a.candidate>0,"reference_negative":lambda a:a.ref_0<-.25}
    output=[]
    for phase,mask in [("all",np.ones(len(test),bool)),("pre_divergence",np.arange(len(test))<first),
                        ("post_divergence",np.arange(len(test))>=first),*[(f"E{i}",phases==i) for i in range(8)]]:
        if not np.any(mask):
            continue
        item=dict(model=name,id=row,phase=phase,ticks=int(mask.sum()),first_divergence_s=first*.02 if divs.size else np.nan,
            recovered=bool(divs.size and (~div.iloc[first:]).any()),contact_mismatch=div[mask].mean(),reason=r["failure_reason"])
        for k in ("ref_0","wheel_0","torque_0","pitch","rate","speed","normal_0","normal_2"):
            item[k]=rms(test.loc[mask,k].to_numpy()-target.loc[mask,k].to_numpy())
        for event,fn in events.items():
            a,b=[np.flatnonzero(fn(v)) for v in (target,test)]
            item[event+"_target"]=a[0]*.02 if a.size else np.nan
            item[event+"_model"]=b[0]*.02 if b.size else np.nan
            if a.size and b.size:
                n=min(30,len(test)-a[0],len(test)-b[0])
                item[event+"_aligned_ref_rmse"]=rms(test.ref_0.to_numpy()[b[0]:b[0]+n]-target.ref_0.to_numpy()[a[0]:a[0]+n])
        output.append(item)
    return output


def model_paths():
    return [("V1",V1)]+[(f"{g}_{s}",WEIGHTS/g/f"{s}.pt") for g in GROUPS for s in SEEDS]


def predict_job(job):
    name,path,split=job
    model=Predictor(path)
    data=sequences(split)
    rows=[]
    for tag,x,target,subset in data:
        starts=np.arange(0,len(x),15)
        teacher=predict_trace(model,x)
        raw,recursive=free_run(model,x,starts,H)
        for h in H:
            valid=starts+h<=len(x)
            if not valid.any():continue
            ii=starts[valid]+h-1
            for method,p in (("teacher",np.clip(teacher[ii],-24,24)),("free",recursive[valid,h-1])):
                rows.append(dict(model=name,id=tag,subset=subset,h=h,method=method,
                    clipped_fraction=np.mean(abs(raw[valid,h-1])>24) if method=="free" else np.mean(abs(teacher[ii])>24),
                    **measures(target[ii],p)))
    pd.DataFrame(rows).to_csv(folder(OUT/"prediction_validation"/split)/(name+".csv"),index=False)


def freeze(execute):
    # Evaluate all competing candidates on validation only; primary ranking is prospective.
    paths=model_paths()
    execute(predict_job,[(n,p,"validation") for n,p in paths if not (OUT/"prediction_validation/validation"/(n+".csv")).exists()])
    d=pd.concat([pd.read_csv(f) for f in (OUT/"prediction_validation/validation").glob("*.csv")])
    rank=d[(d.subset=="dynamic")&(d.h==100)&(d.method=="free")].groupby("model").rmse.median().sort_values()
    idx=pd.read_csv(DATA/"validation_trajectories.csv").groupby("source_type").head(2)
    rows=execute(physical,[(p,n,"validation",tag) for n,p in paths for tag in idx.trajectory_id])
    phys=pd.DataFrame([r for group in rows for r in group])
    phys.to_csv(folder(OUT/"closed_loop")/"validation.csv",index=False)
    phys=phys[phys.phase=="E5"].groupby("model").ref_0.median()
    ranked=sorted((rank[n],phys.get(n,np.inf),n) for n,_ in paths if n!="V1")
    name=ranked[0][-1]
    path=dict(paths)[name]
    copyfile(path,V2)
    state=torch.load(V2,map_location="cpu",weights_only=True)
    write_json(WEIGHTS/"normalization.json",state["norms"])
    write_json(WEIGHTS/"model_config.yaml",state["config"])
    write_json(WEIGHTS/"training_manifest.json",dict(candidates={k:digest(p) for k,p in paths},validation_scores=rank.to_dict()))
    write_json(WEIGHTS/"freeze_manifest.json",dict(name=name,path=str(V2),sha256=digest(V2),selection="validation only",e5_validation=float(phys.get(name,np.nan))))
    print("Frozen V2",name,ranked[0],flush=True)


def stage_ident(stage,a,execute):
    if stage=="dataset-audit":
        return coverage()
    if stage=="train-actuator-ablation":
        for g in GROUPS:
            if a.group and g!=a.group:continue
            if a.dataset and (g[1]=="1")!=(a.dataset=="expanded"):continue
            if a.loss_mode and (g[2]=="1")!=(a.loss_mode=="extended"):continue
            if a.rollout_horizon and (g[2]=="1")!=(a.rollout_horizon==50):continue
            for s in ([a.actuator_seed] if a.actuator_seed else SEEDS):
                fit(g,s)
    elif stage=="freeze-v2":
        if not V2.exists() or not (WEIGHTS/"freeze_manifest.json").exists():
            freeze(execute)
    elif stage=="prediction-evaluation":
        assert digest(V2)==load_config(WEIGHTS/"freeze_manifest.json")["sha256"]
        execute(predict_job,[(n,p,"test") for n,p in model_paths() if not (OUT/"prediction_validation/test"/(n+".csv")).exists()])
    elif stage=="closed-loop":
        idx=pd.read_csv(DATA/"test_trajectories.csv").groupby("source_type").head(3)
        rows=execute(physical,[(p,n,"test",tag) for n,p in [("True",None),("Ideal",None),*model_paths()] for tag in idx.trajectory_id])
        pd.DataFrame([r for g in rows for r in g]).to_csv(OUT/"closed_loop/test.csv",index=False)
