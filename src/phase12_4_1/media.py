"""Real-data figures and frame-synchronized MuJoCo rollouts for the 12.4.1 study."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..experiments import write_json
from ..model import ROOT, load_config
from ..phase12_2.media import bars, panel
from ..phase12_3.evaluation import policy_path
from ..phase12_3.media import video
from ..phase12_4.environment import SwingEnv
from ..phase12_4.evaluation import checkpoint
from ..phase12_4.media import keyframes, record_replay, replay_job, trajectory
from ..phase12_4.plant import Start, g2_observation
from ..phase12_4.training import ground_cases
from .capture import CaptureEnv, style_for
from .capture_study import chosen_checkpoint
from .common import MODE, SEEDS, evaluator, new_path, predict, protocol
from .coordination import play
from .dataset import tracks
from .guards import get_guard


def read(path):
    return pd.read_csv(path) if path.exists() and path.stat().st_size>4 else pd.DataFrame()


def figures(out,root):
    f=out/"figures"
    f.mkdir(exist_ok=True)
    src=out/"handover_diagnostics"
    scans=read(src/"candidate_rollouts.csv")
    if len(scans):
        q=scans[scans.backend=="true"]
        for key,x,y,xlabel,ylabel in (("pitch_rate","pitch","rate","Pitch [deg]","Pitch rate [rad/s]"),
                       ("pitch_speed","pitch","speed","Pitch [deg]","World speed [m/s]"),
                       ("pending_rate","pending","rate","Pending peak command [–]","Pitch rate [rad/s]")):
            fig,ax=plt.subplots(figsize=(8.6,4.7))
            for success,c in ((False,"#b95845"),(True,"#269278")):
                sample=q[q.success_10==success]
                ax.scatter(sample[x],sample[y],s=13,c=c,alpha=.44,label="10 s captured" if success else "10 s failed")
            ax.set(xlabel=xlabel,ylabel=ylabel,title="Measured branch outcomes · frozen G2 in True · 50 Hz endpoints")
            ax.legend(frameon=False)
            ax.grid(alpha=.22)
            fig.tight_layout()
            fig.savefig(f/f"recoverability_{key}.png",dpi=170)
            plt.close(fig)
    a=read(src/"window_ablation.csv")
    if len(a):
        order=sorted(a.window.unique())
        pivot=a.pivot(index="window",columns="group",values="rate_balance_60").reindex(order)
        bars(f/"window_ablation.png","Identical last checkpoint and starts · True · seed 42",
             pivot.index,{g:pivot[g] for g in pivot},"Full 60 s success fraction")
    a=read(src/"checkpoint_window_factorial.csv")
    if len(a):
        z=a[a.group=="S3"].copy()
        z["setting"]=z.checkpoint+" "+z.window
        pivot=z.pivot(index="seed",columns="setting",values="rate_balance_60")
        bars(f/"checkpoint_window.png","Crossed checkpoint and guard · S3 in True · 30 held-out starts per seed",
             pivot.index.astype(str),{g:pivot[g] for g in pivot},"Full 60 s success fraction")
    x=read(src/"oracle_handover_upper_bound.csv")
    if len(x):
        z=x.query('checkpoint=="best" and window=="W0"').copy()
        z["id"]=z.backend.str.replace("learned_reference","B")+"/"+z.source
        bars(f/"oracle_failure_mechanisms.png","Retrospective branch scan · finite candidate upper bound",
             z.id,{"Empirically recoverable":z.recoverable,"Missed":z.missed,"Mismatch":z.unmatched,
                   "Wrong switch":z.wrong},"Independent trajectories")
    s=read(out/"dataset_audit/split.csv")
    if len(s):
        pivot=s.pivot(index="split",columns="backend",values="trajectories")
        bars(f/"data_split.png","Trajectory-level split before state selection",
             pivot.index,{g:pivot[g] for g in pivot},"Independent trajectory count")
    tests=read(out/"capture_evaluation/summary.csv")
    if len(tests):
        q=tests[(tests.test_actuator.astype(str).str.lower()=="true")&(tests.subset=="dynamic")&
                (tests.train_actuator=="learned_reference")]
        if len(q):
            bars(f/"capture_heldout.png","Bank of independent True endpoints · Learned B-trained capture",
                 q.group,{"10 s":q.rate_success_10,"60 s":q.rate_success_60,"Low speed":q.rate_low_speed_10},
                 "Success fraction · all 90 endpoints")
    per_case=read(out/"capture_evaluation/episodes.csv")
    if len(per_case):
        z=per_case[(per_case.test_actuator.astype(str).str.lower()=="true") &
                   (per_case.train_actuator=="learned_reference") & (per_case.subset=="dynamic") &
                   per_case.group.isin(("C0","C3"))]
        if len(z):
            fig,axes=plt.subplots(1,2,figsize=(10.2,4.2),sharex=True,sharey=True)
            for ax,(group,sample) in zip(axes,z.groupby("group")):
                for ok,color in ((False,"#b95845"),(True,"#269278")):
                    rows=sample[sample.success_10==ok]
                    ax.scatter(rows.pitch,rows.rate,s=19,alpha=.55,c=color,
                               label=f"{'Captured' if ok else 'Failed'} ({len(rows)})")
                ax.set(title=group,xlabel="Pitch [deg]")
                ax.legend(frameon=False,fontsize=8)
                ax.grid(alpha=.2)
            axes[0].set_ylabel("Pitch rate [rad/s]")
            fig.suptitle("Same 30 independent True endpoints × 3 policy seeds")
            fig.tight_layout()
            fig.savefig(f/"capture_region_g2_c3.png",dpi=170)
            plt.close(fig)
    cross=read(out/"coordination_cross_seed/by_seed.csv")
    if len(cross):
        fig,axes=plt.subplots(1,2,figsize=(8.6,4.1))
        for ax,(label,sample) in zip(axes,cross.groupby("combo")):
            matrix=sample.pivot(index="seed",columns="capture_seed",values="success_60").sort_index()
            ax.imshow(matrix,cmap="Blues",vmin=0,vmax=30)
            ax.set_xticks(range(3),matrix.columns)
            ax.set_yticks(range(3),matrix.index)
            ax.set(title=label,xlabel="Capture seed",ylabel="Frozen swing seed")
            for i in range(3):
                for j in range(3):
                    value=matrix.iloc[i,j]
                    ax.text(j,i,f"{value}/30",ha="center",va="center",color="white" if value>17 else "#192d45")
        fig.suptitle("Paired natural starts · correlated cross-seed diagnostic")
        fig.tight_layout()
        fig.savefig(f/"cross_seed_60s.png",dpi=170)
        plt.close(fig)
    rows=[]
    for mode in MODE:
        for group in ("C0-Control","C1","C2","C3"):
            series=[]
            for seed in SEEDS:
                p=new_path(root,"capture",group,mode,seed).parent
                v=read(p/"validation.csv")
                if not (p/"run.json").exists() or not len(v):
                    continue
                series.append((v,seed))
                x=json.loads((p/"run.json").read_text(encoding="utf-8"))
                rows.append(dict(mode=mode,group=group,seed=seed,steps=x["interaction_steps"],
                                 prior_steps=x["original_g2_steps"],seconds=x["actual_wall_seconds"],
                                 stage=x["final_stage"],dyn_best=v.dyn_success.max(),artificial_best=v.art_success.max()))
            if series:
                plots=[(label,"Control steps [thousands]",[(v.steps/1000,v[k],str(seed)) for v,seed in series])
                       for k,label in (("dyn_success","Dynamic validation 10 s"),("art_success","Artificial validation 10 s"),
                                       ("dyn_low_speed","Low-speed dynamic fraction"),("next_stage","Curriculum stage"))]
                panel(f/f"learn_capture_{mode}_{group}.png",f"{group} capture PPO · {mode}",plots,
                      source="Independent native validation · no test-set checkpoint selection")
    if rows:
        pd.DataFrame(rows).to_csv(out/"capture_training_index.csv",index=False)
    w=read(out/"guard_selection/development_scores.csv")
    if len(w):
        z=w.groupby("guard").agg(n=("n","sum"),successes=("successes","sum"),switches=("switches","sum"),wrong=("wrong","sum"))
        bars(f/"guard_development.png","Causal simulation and sensor profiles · validation trajectories",
             z.index,{"Capture / trajectories":z.successes/z.n,"Wrong / trajectories":z.wrong/z.n},"Fraction")
    for name in ("coordination","coordination_pilot"):
        data=read(out/name/"summary.csv")
        if len(data):
            z=data[(data.variant=="common")&(data.test_actuator.astype(str).str.lower()=="true")]
            bars(f/f"{name}.png",f"{name.replace('_',' ')} · common causal guard · True Synthetic",
                 z.combo,{"Lift":z.rate_two_wheel,"Switch":z.rate_switch,"10 s":z.rate_success_10,"60 s":z.rate_success_60},
                 "Success fraction across all planned ground starts")
    for mode in MODE:
        v=read(out/f"swingup_pilot/{mode}/U3/42/validation.csv")
        if len(v):
            panel(f/f"swingup_credit_{mode}.png","U3 finite pilot · actual frozen capture terminal credit",[
                (label,"Swing-up actor steps [thousands]",[(v.steps/1000,v[k],mode)]) for k,label in (
                    ("rollouts","Verified terminal rollouts"),("extra_steps","Extra capture control ticks"),
                    ("natural_rollouts","Natural-ground terminal rollouts"),("natural_support","Validation ground lift"))],
                source="Pilot only · training credit made of actual simulated captures · not an official task result")


def replay_branch(out,key,track,tick,capture_path,*,duration=10.):
    from collections import deque
    env=SwingEnv(track["backend"],stage=3,permit_switch=False)
    obs,_=env.reset(seed=track["rng_seed"],options={"start":track["start"]})
    cap=evaluator(capture_path)
    swing=None if track["source"]=="B0" else evaluator(checkpoint(ROOT,track["source"],track["seed"],track["tag"]))
    points=deque(maxlen=protocol()["short_history"]+1)
    rows=[]; pos=[]; vel=[]
    def append(skill,status="rolling"):
        r=env.robot
        data=r.sample()
        data.update(skill=skill,status=status,external_x_N=float(r.data.xfrc_applied[r.base,0]),
                    external_y_N=float(r.data.xfrc_applied[r.base,1]))
        rows.append(data);pos.append(r.data.qpos.copy());vel.append(r.data.qvel.copy())
    points.append(g2_observation(env.plant,env.measurement))
    append("swing")
    for k in range(tick):
        if swing is None:
            acts=track["commands"]
            u=acts[k] if k<len(acts) else 0.
        else:
            u=float(predict(swing,obs[None])[0,0])
        obs,_,end,cut,info=env.step([u])
        if end or cut:
            raise RuntimeError("Preroll ended before a saved physically legal candidate")
        points.append(g2_observation(env.plant,env.measurement))
        append("swing")
    selected=next(s for s in track["states"] if s["tick"]==tick)
    np.testing.assert_allclose(pos[-1],selected["state"]["qpos"],atol=1e-10,rtol=0)
    np.testing.assert_allclose(vel[-1],selected["state"]["qvel"],atol=1e-10,rtol=0)
    when=float(env.robot.data.time)
    capture=CaptureEnv(track["backend"],style=style_for(cap))
    obs=capture.attach(env.plant,duration,points,env.measurement)
    cut=False
    for _ in range(round(duration/.02)):
        u=predict(cap,obs[None])[0]
        obs,_,end,cut,info=capture.step(u)
        append("capture",info["reason"] or "rolling")
        if end or cut:
            break
    passed=float(env.robot.data.time)-when
    rec={"switch_s":when,"failure_reason":info["reason"],"capture_10":passed>=9.999 and
         (cut or passed>10.001),"balance_60":bool(cut and duration==60.)}
    return record_replay(out,key,rows,pos,vel,env.robot,track["start"],rec,capture_path,track["source"],
                         track["backend"],track["seed"])


def replay_task(out,key,combo,mode,case,swing_path,cap_path,rule,*,duration=10.,seed=42):
    actor=evaluator(swing_path) if swing_path else None
    cap=evaluator(cap_path) if cap_path else None
    stats,_,ep=play(mode,[case],actor,cap,rule,duration=duration,baseline=combo=="B0",record=True)
    x=ep[0]
    rows,pos,vel=map(list,zip(*x.replay))
    a=stats[0]
    metrics={"switch_s":a.get("switch_s"),"failure_reason":a["reason"],"capture_10":a["success_10"],
             "balance_60":a["success_60"]}
    return record_replay(out,key,rows,pos,vel,x.swing.robot,case,metrics,swing_path,combo,mode,seed)



def render(out,root,*,skip_completed=False):
    media=root/"media/videos/phase12_4_1"
    media.mkdir(parents=True,exist_ok=True)
    (out/"figures").mkdir(exist_ok=True)
    from .common import BANK, OUT
    bank=BANK if out==OUT else out/"bank"
    manifest=[]
    manifest_path=media/"manifest.json"
    saved={m["file"]:m for m in json.loads(manifest_path.read_text(encoding="utf-8"))} if (
        skip_completed and manifest_path.exists()) else {}
    def register(name,title,keys,labels,gif=False):
        filename=f"{name}.mp4"
        m=saved.get(filename) if (media/filename).exists() else None
        if m is None or (gif and not (media/f"{name}.gif").exists()):
            m=video(out,media,name,title,keys,labels,gif=gif)
        v=[json.loads((out/"replays"/f"{key}.json").read_text(encoding="utf-8")) for key in keys]
        m["outcomes"]=[dict(controller=x["controller"],actuator=x["testing_actuator"],switch_s=x["switch_s"],
                     success_10=x["success_10"],success_60=x["success_60"],reason=x["stop_reason"]) for x in v]
        m["scope"]="Retrospective diagnostics" if any(k.startswith(("timing_","capture_","seed_","retrospective_")) for k in keys) else "Causal control"
        manifest.append(m)
        write_json(manifest_path,manifest)
    library={t["trajectory_id"]:t for s in ("validation","test","unseen","perturbed_test")
             for t in tracks(bank,"true",s)}
    d=read(out/"handover_diagnostics/candidate_rollouts.csv")
    q=d.query("backend=='true' and source=='S2'")
    found=next(((name,subset) for name,subset in q.groupby("trajectory_id") if subset.success_10.any()
                and (~subset.success_10).any()),None)
    if found:
        name,subset=found
        track=library[name]
        lo=int(subset[~subset.success_10].iloc[0].tick)
        hi=int(subset[subset.success_10].iloc[0].tick)
        seed=int(subset.iloc[0].capture_seed)
        owner=policy_path(ROOT,"G2",seed)
        keys=[replay_branch(out,f"timing_{i}",track,k,owner) for i,k in enumerate((lo,hi))]
        register("same_swing_different_handover","Retrospective branches on one frozen S2 trajectory",
                 keys,[f"Candidate {lo*.02:.2f}s / failure",f"Candidate {hi*.02:.2f}s / recovered"])
    h=read(out/"capture_evaluation/episodes.csv")
    c=h[(h.group=="C2")&(h.train_actuator=="learned_reference")&(h.test_actuator.astype(str).str.lower()=="true")&
        (h.subset=="dynamic")&h.success_60&h.original_G2_success.eq(False)]
    c=c[c.trajectory_id.isin(library)]
    if len(c):
        item=c.iloc[0]
        name=item.trajectory_id
        trace=library[name]
        starting=json.loads((out/"capture_evaluation/formal_starts.json").read_text(encoding="utf-8"))["true"]
        tick=next(x["tick"] for x in starting if x["trajectory"]==name)
        s=int(item.seed)
        a=policy_path(ROOT,"G2",s)
        b=chosen_checkpoint(root,out,"learned_reference",s)
        directions=[replay_branch(out,f"capture_{i}",trace,tick,p) for i,p in enumerate((a,b))]
        register("same_state_original_vs_capture","Same actual joint state · frozen original G2 and C2",
                 directions,["Original G2","G2-Capture / C2"],gif=True)
        trajectory(out,directions[-1],"An independently held-out dynamic endpoint")
        key=replay_branch(out,"retrospective_learning_policy_60",trace,tick,b,duration=60.)
        register("retrospective_snapshot_capture_60s","Retrospective endpoint branch · actual 60 s balance",
                 [key],["C2 / selected offline endpoint"])
        keyframes(out,key)
        keys=[replay_branch(out,f"seed_{s2}",trace,tick,chosen_checkpoint(root,out,"learned_reference",s2))
              for s2 in SEEDS]
        register("capture_three_seeds","Same held-out state · three independent C2 PPO training seeds",
                 keys,[f"C2 seed {s2}" for s2 in SEEDS])
    cases=ground_cases(protocol()["test_seed"]+1907,protocol()["task_eval_cases"],.045)
    rule=get_guard(out)
    from .windows import rules
    window_cases=load_config(out/"handover_diagnostics/window_protocol.json")["test_starts"]
    window_rows=read(out/"handover_diagnostics/window_episodes.csv")
    hit=window_rows[(window_rows.group=="S3")&(window_rows.seed==42)&(window_rows.checkpoint=="last")&
                    (window_rows.window=="W1")&window_rows.capture_10].iloc[0]
    same_start=Start(**window_cases[int(hit.case_id)])
    same_swing=checkpoint(ROOT,"S3",42,"last")
    same_capture=policy_path(ROOT,"G2",42)
    comparisons=[replay_job(out,f"window_{key}","S3","true",same_start,same_swing,
                            seconds=10.,settings={"bound": rules()[key]}) for key in ("W0","W1")]
    comparisons.append(replay_task(out,"window_new","S3","true",same_start,same_swing,same_capture,rule))
    register("causal_window_three_profiles","Same S3 last checkpoint and True start · causal guards",
             comparisons,["W0 main window","W1 early window","New common causal guard"])
    for mode,combo in (("learned_reference",""),("true","T-")):
        pil=out/"swingup_pilot"/mode/"U3"/"42"/"best.zip"
        s=42
        orig=checkpoint(ROOT,"S2" if mode=="learned_reference" else "S3",s)
        cap=chosen_checkpoint(root,out,mode,s)
        original=policy_path(ROOT,"G2",s)
        panels=[("A",orig,original),("B",orig,cap)]
        if pil.exists():
            panels.extend([("C",pil,original),("D",pil,cap)])
        keys=[replay_task(out,f"matrix_{mode}_{p}",combo+p,"true",cases[4],x,y,rule)
              for p,x,y in panels]
        register(f"coordination_{mode}","Common causal guard · limited-budget cells marked",
                 keys,[combo+p+(" / pilot U3" if p in ("C","D") else " / original swing") for p,_,_ in panels])
        if mode=="learned_reference" and pil.exists():
            register("old_s2_vs_pilot_u3_endpoint","Original and pilot swing endpoint quality in the same True start",
                     [keys[1],keys[3]],["Original S2 / C2","Limited random-initialized U3 / C2"])
            trajectory(out,keys[1],"Original S2 endpoint and actuator trace")
            trajectory(out,keys[3],"U3 pilot endpoint and actuator trace")
    native=checkpoint(ROOT,"S2",42)
    new=chosen_checkpoint(root,out,"learned_reference",42)
    kl=[replay_task(out,f"transfer_{m}","B",m,cases[3],native,new,rule) for m in MODE]
    register("learned_b_to_true","Frozen Learned B-trained skills · same physical start",
             kl,["B test actuator","True test actuator"])
    h=read(out/"coordination/episodes.csv")
    m=h[(h.variant=="common")&(h.test_actuator.astype(str).str.lower()=="true")&h.success_60&(h.combo=="T-B")] if len(h) else h
    if len(m):
        item=m.iloc[len(m)//2]
        s=int(item.seed)
        p=checkpoint(ROOT,"S3",s)
        cp=chosen_checkpoint(root,out,"true",s)
        case=cases[int(item.case_id)]
        k=replay_task(out,"causal_replacement_60","T-B","true",case,p,cp,rule,duration=60.,seed=s)
        register("causal_capture_replacement_60s","Causal T-B replacement trial · original swing and new capture",
                 [k],["T-B / frozen common causal guard"])
        keyframes(out,k)
        baselines=[replay_task(out,"feedback_baseline_same","B0","true",case,None,None,rule),
                   replay_task(out,"feedback_new_capture_same","T-B","true",case,p,cp,rule,seed=s)]
        register("feedback_vs_new_capture","Traditional baseline and PPO capture, paired start",
                 baselines,["B0 fixed + feedback","T-B PPO skills"])
    else:
        baselines=[replay_task(out,"feedback_baseline_same","B0","true",cases[8],None,None,rule),
                   replay_task(out,"feedback_new_capture_same","B","true",cases[8],native,new,rule)]
        register("feedback_vs_new_capture","Paired physical start, filmed to actual failure",
                 baselines,["B0 fixed + feedback","B PPO skills"])
    failure=[replay_task(out,f"failure_{i}",g,"true",cases[2],native,cap,rule)
             for i,(g,cap) in enumerate((("A",policy_path(ROOT,"G2",42)),("B",new)))]
    register("paired_swing_failures","Failure modes in True Synthetic · original S2 swing",
             failure,["A / original capture","B / new capture"])
    confirmed=read(out/"coordination_confirmed_capture/episodes.csv")
    if len(confirmed):
        x=confirmed[confirmed.test_actuator.astype(str).str.lower()=="true"]
        a=x[x.combo=="A"].set_index(["seed","case_id"])
        b=x[x.combo=="B"].set_index(["seed","case_id"])
        successes=b[b.success_60 & ~a.success_60]
        if len(successes):
            seed,case_id=successes.index[0]
            selection=load_config(out/"capture_evaluation/frozen_selection.json")
            chosen=selection["validation_group_ranking_winner"]["learned_reference"]["seeds"]
            cap=root/next(r["checkpoint"] for r in chosen if r["seed"]==seed)
            swing=checkpoint(ROOT,"S2",int(seed))
            k=replay_task(out,"c3_causal_transfer_60","B","true",cases[int(case_id)],swing,cap,rule,
                          duration=60.,seed=int(seed))
            register("causal_c3_learned_b_to_true_60s","Learned B PPO in True · causal C3 replacement",
                     [k],[f"Frozen S2 and C3 / seed {seed} / paired case {case_id}"],gif=True)
            keyframes(out,k)
            reference=replay_task(out,"g2_reference_on_c3_start","A","true",cases[int(case_id)],swing,
                                  policy_path(ROOT,"G2",seed),rule,seed=int(seed))
            replacement=replay_task(out,"c3_short_on_same_start","B","true",cases[int(case_id)],swing,
                                   cap,rule,seed=int(seed))
            register("learned_b_to_true_c3_vs_g2","Both skills trained in Learned B · test in True Synthetic",
                     [reference,replacement],["Original S2 + G2","Original S2 + C3"])
    traditional=h[(h.variant=="common")&(h.combo=="B0")&h.success_60] if len(h) else h
    pilot=out/"swingup_pilot/true/U3/42/best.zip"
    if len(traditional) and pilot.exists():
        case=cases[int(traditional.iloc[0].case_id)]
        cap=chosen_checkpoint(root,out,"true",42)
        pair=[replay_task(out,"traditional_win","B0","true",case,None,None,rule),
              replay_task(out,"pilot_pure_ppo_failure","T-D","true",case,pilot,cap,rule)]
        register("traditional_advantage_paired","Same True start · traditional advantage and new PPO pilot",
                 pair,["B0 fixed commands + feedback","Limited U3 + C2 pilot"])
    return manifest
