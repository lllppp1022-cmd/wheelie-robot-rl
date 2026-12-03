"""Secondary full-pass budget, original balance regimes and task-specific event checks."""
from time import perf_counter

from .common import *
from .ident import bank, GROUPS,tensors,network,norm,make_blocks,recurrent,DEVICE,predict_trace,Predictor
from .data import sequences
from ..phase12_2.dataset import data_dir,load_episodes
from ..phase12_2.learning import simultaneous


def full_pass():
    rows=[]
    for group in GROUPS:
        seq,x,y=bank("train",group[1]=="1")
        seed=42
        cp=torch.load(MODELS/"actuator"/group/"42.pt",map_location="cpu",weights_only=True)
        old=torch.load(ROOT/"models/phase12_2/reference/b_seed42.pt",map_location="cpu",weights_only=True)
        net=network(60).to(DEVICE)
        net.load_state_dict(old["state"])
        stats=[tensors(cp["norms"][key]) for key in ("x_mean","x_scale","y_mean","y_scale")]
        a,b,c,d=[tensors(old["norms"][key]) for key in ("x_mean","x_scale","y_mean","y_scale")]
        with torch.no_grad():
            net[0].bias.add_(net[0].weight@((stats[0]-a)/b));net[0].weight.mul_(stats[1]/b)
            net[-1].weight.mul_(d/stats[3]);net[-1].bias.copy_((net[-1].bias*d+c-stats[2])/stats[3])
        opt=torch.optim.Adam(net.parameters(),lr=.0003)
        v=[(s,y) for _,s,y,_ in sequences("validation") if len(s)>=100]
        val=make_blocks(v,100,30,3,np.random.default_rng(243003),40)
        xx=(tensors(x)-stats[0])/stats[1];yy=(tensors(y)-stats[2])/stats[3]
        g=torch.Generator().manual_seed(seed+99)
        pairs=[(s,y) for _,s,y,_ in seq if len(s)>=50]
        rng=np.random.default_rng(seed+159);t=perf_counter()
        h=10 if group[2]=="0" else 25
        ids=torch.randperm(len(x),generator=g)
        for ix in ids.split(4096):
            ix=ix.to(DEVICE);l=(net(xx[ix])-yy[ix]).square().mean()
            opt.zero_grad();l.backward();opt.step()
        for k in range(24):
            l=recurrent(net,make_blocks(pairs,h,30,3,rng,40),stats)
            opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        with torch.no_grad():score=float(recurrent(net,val,stats).sqrt()*stats[3])
        rows.append(dict(group=group,seed=seed,complete_epochs=1,single_rows=len(x),roll_steps=h,
            updates=int(np.ceil(len(x)/4096))+24,validation_100_rmse=score,seconds=perf_counter()-t))
    pd.DataFrame(rows).to_csv(folder(OUT/"actuator_ablation")/"one_complete_pass.csv",index=False)


def original_regimes():
    rows=[]
    for name,path in (("V1",V1),("V2",V2)):
        model=Predictor(path)
        for m,a in load_episodes(data_dir(ROOT,"full"),"test"):
            x,y=simultaneous(a,"B");p=predict_trace(model,x)
            for label,mask in (("all",np.ones_like(y,bool)),("low_ref",abs(y)<1.)):
                if mask.any():
                    rows.append(dict(model=name,id=m["id"],scenario=m["scenario"],subset=label,rows=mask.sum(),
                       teacher_rmse=np.sqrt(np.mean((p[mask]-y[mask])**2))))
    pd.DataFrame(rows).to_csv(OUT/"prediction_validation/original_regimes.csv",index=False)


if __name__=="__main__":
    full_pass();original_regimes()
