"""Physical load analysis, preregistered model choice and parameter sensitivity."""
from hashlib import sha256
import json
from itertools import product

import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT, WHEELS, load_config
from .closed_loop import FROZEN, benchmark, get_checkpoints, paired_error, trial
from .dataset import GROUP_INDEX, altered_mechanics, load_episodes
from .learning import Predictor, model_folder, simultaneous
from .prediction import free_run, measures, predict_trace
from .simulation import DT, nominal


def response(frame):
    speed=frame[[f"wheel_speed_{w}" for w in WHEELS]].mean(axis=1)
    ref=frame[[f"wheel_ref_{w}" for w in WHEELS]].mean(axis=1)
    t=frame.time.to_numpy()-DT
    steady=float(speed[t>=2.15][t[t>=2.15]<2.4].mean())
    target=float(ref[t>=2.15][t[t>=2.15]<2.4].mean())
    sample_time=frame.time.to_numpy()
    t90=sample_time[(t>=.5-1e-9)&(t<2.4)&(speed>=.9*target)]
    crossings=sample_time[(t>=4.7-1e-9)&(t<6.4)&(speed>=0.)]
    sine=(t>=7)&(t<9)
    omega=2*np.pi*.75
    X=np.c_[np.sin(omega*(t[sine]-7)),np.cos(omega*(t[sine]-7)),np.ones(sine.sum())]
    c=np.linalg.lstsq(X,speed[sine],rcond=None)[0]
    i=np.linalg.lstsq(X,frame.command_linear[sine],rcond=None)[0]
    phase=np.angle(complex(i[0],i[1])/complex(c[0],c[1])*np.exp(1j*omega*DT))
    rotor=frame[[f"wheel_torque_{w}" for w in WHEELS]].to_numpy()
    return dict(positive_t90_s=float(t90[0]-.5) if len(t90) else None,steady_speed=float(steady),
                gain_rad_s_per_unit=float(steady/.32),reversal_cross_s=float(crossings[0]-4.7) if len(crossings) else None,
                phase_lag_deg=float(np.degrees(phase)),rms_torque_Nm=float(np.sqrt(np.mean(rotor**2))))


def load_study(data,validation_dir,out,residual_file=None):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for mode,variant in product(("ideal","true"),("air","ground")):
        f=pd.read_csv(validation_dir/f"{mode}_{variant}.csv")
        rows.append(dict(mode=mode,condition=variant,**response(f)))
    rows=pd.DataFrame(rows)
    rows.to_csv(out/"step_reversal_phase.csv",index=False)
    pairs={}
    for mode in ("ideal","true"):
        a,g=[pd.read_csv(validation_dir/f"{mode}_{v}.csv") for v in ("air","ground")]
        profile_rows=rows[rows["mode"]==mode].set_index("condition")
        pairs[mode]={}
        for key in ("wheel_speed","wheel_ref","wheel_torque"):
            fields=[f"{key}_{w}" for w in WHEELS]
            pairs[mode][key+"_rmse"]=float(np.sqrt(np.mean((a[fields].to_numpy()-g[fields].to_numpy())**2)))
        for key in ("positive_t90_s","gain_rad_s_per_unit","reversal_cross_s","phase_lag_deg","rms_torque_Nm"):
            diff=profile_rows.loc["ground",key]-profile_rows.loc["air",key]
            pairs[mode]["ground_minus_air_"+key]=float(diff) if np.isfinite(diff) else None
    samples=[]
    for meta,arr in load_episodes(data,"test"):
        if meta["scenario"]!="balance":
            continue
        support=arr[:,GROUP_INDEX["contact_state"]]
        selected=(support[:,:2].all(1)) & (~support[:,2:].any(1))
        if not selected.any():
            continue
        for label,subset in (("front_loaded",slice(0,2)),("rear_air",slice(2,4))):
            f=lambda g:arr[selected,GROUP_INDEX[g]][:,subset]
            samples.append({"episode":meta["id"],"axle":label,"samples":f("wheel_ref").size,
                            "normal_N":float(np.mean(f("normal_force"))),
                            "reference_speed_rmse":float(np.sqrt(np.mean((f("wheel_ref")-f("wheel_speed_next"))**2))),
                            "torque_rms_Nm":float(np.sqrt(np.mean(f("wheel_torque")**2)))})
    pd.DataFrame(samples).to_csv(out/"two_wheel_axle_load.csv",index=False)
    if residual_file and residual_file.exists():
        data=pd.read_csv(residual_file)
        cols=("force","torque","pitch","pitch_rate","imu_ax")
        pd.DataFrame(dict(feature=cols,pearson_signed=[data.residual.corr(data[x]) for x in cols],
                          pearson_absolute=[data.residual.abs().corr(data[x].abs()) for x in cols])).to_csv(
                              out/"residual_correlations.csv",index=False)
        data["force_bin"]=pd.cut(data.force,[-1,1,25,60,100,160,400,10000],include_lowest=True)
        data.groupby(["force_bin"],observed=True).residual.agg(
            samples="size",mean="mean",rmse=lambda x:np.sqrt(np.mean(x*x))).to_csv(out/"load_binned_error.csv")
    write_json(out/"paired_load_summary.json",pairs)
    return pairs


def validation_candidates(root,data,out,protocol):
    """Choose candidates using only validation episodes and separate development rollouts."""
    out.mkdir(parents=True,exist_ok=True)
    hypotheses=[]
    val=load_episodes(data,"validation")
    limits=protocol["thresholds"]
    for kind,path_label in (("A","a_seed"),("B","b_seed"),("C","c_seed")):
        candidates=sorted(f for f in model_folder(root,kind).glob("*.pt") if f.stem.startswith(path_label) or "roll" in f.stem)
        for path in candidates:
            net=Predictor(path)
            y,p,yr,pr,last,z=[],[],[],[],[],[]
            for meta,arr in val:
                seq,truth=simultaneous(arr,kind,net.features)
                p.append(predict_trace(net,seq))
                y.append(truth)
                if len(arr)>=50:
                    ids=np.arange(0,len(arr)-49,150)
                    _,rr=free_run(net,seq,ids,[50])
                    yr.append(truth[ids+49])
                    pr.append(rr[:,-1])
            for command in (0.,.35):
                steady=np.zeros((650,4,net.width),dtype=np.float32)
                steady[:,:,0]=command
                raw,est=free_run(net,steady,np.array([0]),[650])
                last.append(float(abs(est[0,-50:].mean()-est[0,-100:-50].mean())))
                z.append(float(np.mean(abs(est[0,-50:]))))
            one=measures(np.concatenate(y),np.concatenate(p))["rmse"]
            persistence=measures(np.concatenate(y),np.concatenate(
                [simultaneous(arr,kind,net.features)[0][:,:,1] for _,arr in val]))["rmse"]
            roll=measures(np.concatenate(yr),np.concatenate(pr))["rmse"]
            hypotheses.append(dict(kind=kind,checkpoint=str(path.relative_to(root)),one_step=one,rollout_1s=roll,
                persistence=persistence,zero_bias=z[0],tail_change=max(last),
                score=one/limits["one_step_rmse"]+roll/limits["rollout_50_rmse"]+z[0]/limits["zero_bias"]))
    df=pd.DataFrame(hypotheses)
    selected={k:df[df.kind==k].sort_values("score").checkpoint.iloc[0] for k in df.kind.unique()}
    networks=get_checkpoints(root,selected)
    control=load_config(FROZEN)
    starts={"ground":{},"balance":{"pitch":control["equilibrium_rad"]+np.radians(-1.6)},
            "wheelie":{},"landing":{"pitch":np.radians(20.),"pitch_rate":np.radians(-29.)}}
    frozen={}
    for scenario,init in starts.items():
        seconds=3. if scenario=="landing" else 10.5 if scenario in ("balance","wheelie") else 7.
        truth,command,base=trial(None,scenario,"true",networks,initial=init,duration=seconds,scheme="validation")
        frozen[scenario]=dict(target=base,comparison={})
        for mode in ("ideal","A1","A2","B","C"):
            if mode not in ("ideal",*networks) and not (mode in ("A1","A2") and "A" in networks):
                continue
            actual,_,result=trial(None,scenario,mode,networks,initial=init,duration=seconds,scheme="validation",
                                   fixed=command if scenario in ("ground","landing") else None)
            frozen[scenario]["comparison"][mode]={**result,**paired_error(actual,truth)}
    rankings=[]
    for mode,kind in (("A1","A"),("A2","A"),("B","B"),("C","C")):
        if kind not in selected:
            continue
        row=df[df.checkpoint==selected[kind]].iloc[0]
        stage={sc:trial["comparison"][mode] for sc,trial in frozen.items()}
        balance_ok=stage["balance"]["success_10s"] or not frozen["balance"]["target"]["success_10s"]
        drive_ok=stage["ground"]["wheel_speed_rmse"]<frozen["ground"]["comparison"]["ideal"]["wheel_speed_rmse"]
        v_ok=stage["ground"]["base_speed_rmse"]<frozen["ground"]["comparison"]["ideal"]["base_speed_rmse"]
        land, ref = stage["landing"],frozen["landing"]["target"]
        contact_ok=(land["rear_touch_s"] is not None and ref["rear_touch_s"] is not None
                    and abs(land["rear_touch_s"]-ref["rear_touch_s"]) < limits["landing_contact_s"])
        impact_ok=(contact_ok and abs(land["rear_impulse_40ms_Ns"]/ref["rear_impulse_40ms_Ns"]-1)
                   < limits["landing_impulse_fraction"])
        wheelie_ok=(abs(stage["wheelie"]["support_s"]-frozen["wheelie"]["target"]["support_s"]) < limits["wheelie_support_s"]
                    and stage["wheelie"]["nonwheel"]==frozen["wheelie"]["target"]["nonwheel"])
        predictor_ok=(row.one_step<min(row.persistence,limits["one_step_rmse"]) and row.rollout_1s<limits["rollout_50_rmse"]
                      and row.zero_bias<limits["zero_bias"] and row.tail_change<.2)
        joint=bool(predictor_ok and drive_ok and v_ok and balance_ok and impact_ok and contact_ok and wheelie_ok)
        # Rank across physical outputs in common units; let failed balance/capture dominate.
        score=stage["ground"]["wheel_speed_rmse"]/24+stage["ground"]["base_speed_rmse"]/2.4+(
            stage["balance"]["pitch_rmse_against_true"]+stage["wheelie"]["pitch_rmse_against_true"])/90
        rankings.append(dict(mode=mode,kind=kind,common_physics_score=float(score),prediction_ok=bool(predictor_ok),
                             balance_ok=bool(balance_ok),drive_ok=bool(drive_ok and v_ok),impact_ok=bool(impact_ok and contact_ok),
                             wheelie_ok=bool(wheelie_ok),ready=joint))
    chosen=min(rankings,key=lambda r:(not r["ready"],r["common_physics_score"]))
    result={"validation_only":True,"checkpoints":selected,
            "sha256":{k:sha256((root/v).read_bytes()).hexdigest() for k,v in selected.items()},
            "recommended_mode":chosen["mode"],"validation_ready":chosen["ready"],"ranking":rankings,"rollouts":frozen}
    df.to_csv(out/"validation_predictors.csv",index=False)
    write_json(out/"freeze_manifest.json",result)
    benchmark(out,networks)
    return result


def sensitivity(root,out,model_manifest,quick=False):
    out.mkdir(parents=True,exist_ok=True)
    checkpoints=get_checkpoints(root,model_manifest["checkpoints"])
    mode=model_manifest["recommended_mode"]
    p,_,a=nominal()
    records=[]
    settings=[]
    for key,values in (("delay",[0,.04,.06,.10,.14,.16]),("deadzone",[0,.03,.06,.09,.12]),
                       ("valve_tau",[.75,1.,1.5]),("rise_tau",[.75,1.,1.5]),("fall_tau",[.75,1.,1.5])):
        for value in values:
            real=a[key]*value if key.endswith("tau") else value
            settings.append((key,value,p,{**a,key:real}))
    for mass in (.9,1.,1.1):
        settings.append(("mass",mass,altered_mechanics(p,mass),a))
    settings.extend([("ballast_x",shift,altered_mechanics(p,ballast_x=shift),a) for shift in (-.025,.025)])
    settings.extend([("friction",mu,altered_mechanics(p,friction=mu),a) for mu in (.60,1.05)])
    settings.extend([("body_inertia",scale,{**p,"chassis_inertia":(np.array(p["chassis_inertia"])*scale).tolist()},a)
                     for scale in (.85,1.15)])
    settings.extend([("joint_delay_deadzone",1.,p,{**a,"delay":.14,"deadzone":.12}),
                     ("joint_heavy_slow",1.,altered_mechanics(p,1.10,-.015),
                      {**a,"rise_tau":.1125,"fall_tau":.18}),
                     ("joint_asymmetric",1.,altered_mechanics(p,asymmetric=True),
                      {**a,"delay":[.04,.10,.04,.10],"deadzone":[.04,.09,.04,.09]}),
                     ("joint_low_friction",1.,altered_mechanics(p,friction=.55),{**a,"delay":.10})])
    cfg=load_config(FROZEN)
    if quick:
        settings=settings[:2]
    for group,level,mechanical,act in settings:
        for scenario in (("ground",) if group not in ("joint_low_friction","joint_heavy_slow","joint_asymmetric")
                         else ("ground","balance","wheelie","landing")):
            initial={"pitch":cfg["equilibrium_rad"]+np.radians(1)} if scenario=="balance" else {}
            if scenario=="landing":initial={"pitch":np.radians(18),"pitch_rate":np.radians(-25)}
            seconds=3. if scenario=="landing" else 6.5 if scenario=="ground" else 10.8
            case=f"{group}_{level:g}"
            truth,commands,t_metrics=trial(out/"traces",scenario,"true",checkpoints,initial=initial,duration=seconds,
                                        case=case,mechanical=mechanical,true_config=act,scheme="sweep")
            pred,_,p_metrics=trial(out/"traces",scenario,mode,checkpoints,initial=initial,duration=seconds,case=case,
                                  mechanical=mechanical,fixed=commands,scheme="sweep")
            records.append(dict(parameter=group,value=level,scenario=scenario,learned_mode=mode,
                                true_support_s=t_metrics["support_s"],learned_support_s=p_metrics["support_s"],
                                true_body_touch=t_metrics["nonwheel"],learned_body_touch=p_metrics["nonwheel"],
                                **paired_error(pred,truth)))
    pd.DataFrame(records).to_csv(out/"sensitivity.csv",index=False)
    impact=[]
    for dt in (.001,.002,.004):
        for backend in ("ideal","true",mode):
            _,_,row=trial(out/"traces","landing",backend,checkpoints,initial={"pitch":np.radians(18.),"pitch_rate":np.radians(-25.)},
                          duration=1.,case=f"dt{dt*1000:g}ms",mechanical={**p,"dt":dt},scheme="sweep")
            impact.append(row)
    pd.DataFrame(impact).to_csv(out/"landing_step_sensitivity.csv",index=False)
