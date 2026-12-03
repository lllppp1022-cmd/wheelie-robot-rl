"""Verify the immutable lineage and expand historically successful Actors."""
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from ..phase12_5ar import evaluation as historical
from ..phase12_5ar.common import Z_STAR
from ..phase12_5ar.training import atomic_model
from .common import BASELINE, MODELS, OLD, OUT, PARENT_GOAL, ROOT, SEEDS, atomic_csv, config, digest, read, report, write_json
from .curriculum import CourseEnv
from .evaluation import fixed_cases, save_evaluation, zero_grades


def git(*args):
    return subprocess.check_output(["git","-c","core.quotepath=false",*args],cwd=ROOT).decode("utf8").splitlines()


def freeze(skip=False):
    output=OUT/"freeze_manifest.json"
    if skip and output.exists():
        previous=read(output)
        dirty=set(git("diff","--name-only",BASELINE,"--"))
        if dirty.intersection(previous["files"]):
            raise ValueError("A frozen tracked file has changed")
        return previous
    for name in ("FINAL_REPORT","BASELINE_FREEZE","INTERFACE_AUDIT","REWARD_AUDIT","NONZERO_VELOCITY_FEASIBILITY",
                 "FIXED_VELOCITY_REPORT","INITIALIZATION_ABLATION","GOAL_CONDITIONING","PLANAR_TERRAIN_CONTACT_AUDIT",
                 "NEXT_STAGE_PHASE12_5B_GATE"):
        (ROOT/"reports"/f"PHASE12_5AR_{name}.md").read_text(encoding="utf8")
    baseline=read(OLD/"freeze_manifest.json")
    germane=[x for x in git("ls-tree","-r","--name-only",BASELINE) if "phase12_5ar" in x.lower() or
             "独立速度跟踪强化学习与多技能连续控制" in x]
    files=sorted(set(baseline["files"]).union(germane))
    changed=set(git("diff","--name-only",BASELINE,"--")).intersection(files)
    if changed:
        raise ValueError(f"Frozen files differ from baseline: {sorted(changed)}")
    hashes={name:digest(ROOT/name) for name in files}
    if any(hashes[k]!=v for k,v in baseline["files"].items()):
        raise ValueError("Prior SHA-256 verification failed")
    terrain=read(OLD/"terrain_freeze_manifest.json")
    for item in terrain["terrain"]:
        if hashes[item["mjcf"]]!=item["sha256"] or any(hashes[k]!=v for k,v in item["assets"].items()):
            raise ValueError("Frozen terrain integrity verification failed")
    assert (terrain["development"],terrain["heldout"])==(210,42)
    write_json(OUT/"terrain_freeze_manifest.json",terrain)
    data=dict(baseline=BASELINE,files=hashes,older=len(baseline["files"]),r_files=len(germane),heldout_scope="hashes only")
    write_json(output,data)
    report("BASELINE_FREEZE",f"# 历史冻结\n\n冻结基线 {BASELINE}。核验 {len(files):,} 个文件，210 个开发地形和 42 个保留布局。")
    print(f"Verified {len(files)} SHA-256 hashes, including {len(germane)} R-phase files",flush=True)
    return data


def catalog():
    records=[]
    for parent,goal in PARENT_GOAL.items():
        for seed in ((2026,) if not goal else SEEDS):
            if not goal:
                path=Z_STAR
                historical_run=read(path.parent/"run.json")
                standalone=historical_run["steps"]
                inherited=historical_run["initial_historical_steps"]
                score=None
            else:
                name="positive" if goal>0 else "negative"
                folder=ROOT/f"models/phase12_5ar/fixed_velocity/TP-ZStar/{seed}/{name}"
                historical_run=read(folder/"run.json")
                path=folder/"validation_best.zip"
                if (historical_run["target"],historical_run["reward"],historical_run["observation"])!=(goal,"VR1","VO2"):
                    raise ValueError(f"Unregistered historical source {path}")
                if digest(path)!=historical_run["weights_sha256"]:
                    raise ValueError(f"Historical actor checksum mismatch {path}")
                validation=pd.read_csv(folder/f"validation_{historical_run['best_at']}.csv")
                score=[float(validation.strict.mean()),float(validation.passed.mean()),
                       -float(validation.last_rmse.fillna(2.).median())]
                standalone=historical_run["step"]
                z=PPO.load(Z_STAR,device="cpu")
                inherited=229376+z.num_timesteps
            actor=PPO.load(path,device="cpu")
            if goal and actor.num_timesteps!=historical_run["best_at"]:
                raise ValueError(f"Checkpoint selected step disagrees with its SB3 metadata: {path}")
            records.append(dict(parent=parent,goal=goal,parent_seed=seed,path=path.relative_to(ROOT).as_posix(),
                sha=digest(path),selected_steps=actor.num_timesteps,historical_budget=standalone,
                historical_inherited_steps=inherited,backend="true",
                observation_dim=int(actor.observation_space.shape[0]),
                observation_schema="H-Compact" if not goal else "VO2 [H-Compact, v_hat/0.35, g/0.20]",
                normalization="fixed feature encoding; no VecNormalize",distribution=type(actor.policy.action_dist).__name__,
                log_std=float(actor.policy.log_std.detach().item()),validation_rank=score,
                actor_shapes={k:list(v.shape) for k,v in actor.policy.state_dict().items()
                              if k.startswith(("mlp_extractor.policy_net","action_net"))},
                critic_shapes={k:list(v.shape) for k,v in actor.policy.state_dict().items()
                               if k.startswith(("mlp_extractor.value_net","value_net"))}))
    chosen={name:max((r for r in records if r["parent"]==name),key=lambda r:r["validation_rank"] or [1.])
            for name in PARENT_GOAL}
    write_json(OUT/"parent_lineage.json",dict(selection="historical validation strict support, then joint success, then lower RMSE",
                                              candidates=records,common=chosen))
    return chosen,records


def source(parent, seed=None):
    lineup=read(OUT/"parent_lineage.json")
    if lineup is None:
        raise RuntimeError("Run parent-reproduction to register the historical lineage")
    return lineup["common"][parent] if seed is None else next(
        r for r in lineup["candidates"] if (r["parent"],r["parent_seed"])==(parent,seed))


def initialize(lineage, env, seed, noise, preserve_goal=False):
    cfg=config()["training"]
    source_path=ROOT/lineage["path"]
    if digest(source_path)!=lineage["sha"]:
        raise ValueError("Historical parent hash changed")
    parent=PPO.load(source_path,device="cpu")
    dim=parent.observation_space.shape[0]
    if dim not in (32,34):
        raise ValueError("Expected original H-Compact or VO2")
    agent=PPO("MlpPolicy",env,device="cpu",seed=seed,n_steps=cfg["rollout"],batch_size=cfg["batch"],
              learning_rate=cfg["learning_rate"],n_epochs=cfg["epochs"],gamma=cfg["gamma"],
              gae_lambda=cfg["gae_lambda"],clip_range=cfg["clip"],target_kl=cfg["target_kl"],
              max_grad_norm=.5,stats_window_size=100,
              policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),activation_fn=torch.nn.Tanh,
                                 log_std_init=noise))
    old=parent.policy.state_dict()
    weights=agent.policy.state_dict()
    stem="mlp_extractor.policy_net.0."
    for k,value in old.items():
        if k.startswith(("mlp_extractor.policy_net","action_net")) and k!=stem+"weight":
            weights[k].copy_(value)
    old_first=old[stem+"weight"]
    if dim==32:
        weights[stem+"weight"].zero_()
        weights[stem+"weight"][:,:32].copy_(old_first)
    else:
        weights[stem+"weight"].copy_(old_first)
        if not preserve_goal:
            weights[stem+"bias"].add_(old_first[:,33]*(lineage["goal"]/.20))
            weights[stem+"weight"][:,33].zero_()
    agent.policy.load_state_dict(weights)
    return parent,agent


def old_results(lineage):
    goal,seed=lineage["goal"],lineage["parent_seed"]
    if goal:
        group="TP-ZStar"
        file=OLD/"initialization_ablation/episodes.csv"
        df=pd.read_csv(file)
        return df[df.group.eq(group)&df.target.eq(goal)&df.training_seed.eq(seed)].reset_index(drop=True)
    return None


def reproduce(skip=False):
    target=OUT/"parent_reproduction"/"summary.csv"
    if skip and target.is_file():
        frame=pd.read_csv(target)
        for i,row in frame[frame.goal.eq(0.)].iterrows():
            path=target.parent/"runs"/f"{row.parent}_{row.parent_seed}_{row.split}"
            cases=pd.read_csv(path.with_suffix(".csv"))
            with np.load(path.with_suffix(".npz")) as signals:
                for case_index,case in cases.iterrows():
                    trace=signals[f"case_{case_index}"]
                    cases.loc[case_index,["passed","grade5"]]=zero_grades(trace,case.strict)
            atomic_csv(cases,path.with_suffix(".csv"))
            frame.loc[i,"passed"]=int(cases.passed.sum())
        atomic_csv(frame,target)
        return frame
    chosen,records=catalog()
    history=read(OLD/"evaluation_protocol.json")
    old_case_seed=history["protocol"]["seed"]["test"]
    rows=[]
    for item in records:
        name,seed,goal=item["parent"],item["parent_seed"],item["goal"]
        path=ROOT/item["path"]
        model=PPO.load(path,device="cpu")
        legacy="Z-Star" if not goal else False
        historical_cases=historical.fixed_trials("test",(goal,),20)
        original=old_results(item)
        fresh=fixed_cases("test",(goal,),20)
        for split,trials in (("historical",historical_cases),("new",fresh)):
            result=historical.evaluate(trials,"true",seed,actor=model,legacy=legacy,source=path)
            rows_=save_evaluation(OUT/"parent_reproduction"/"runs"/f"{name}_{seed}_{split}",result,trials)[0]
            expected=int(original.passed.sum()) if split=="historical" and original is not None else None
            if expected is not None and int(rows_.passed.sum())!=expected:
                raise ValueError(f"Parent historical replay differs for {name} seed {seed}")
            rows.append(dict(parent=name,parent_seed=seed,split=split,goal=goal,episodes=len(rows_),
                             strict=int(rows_.strict.sum()),passed=int(rows_.passed.sum()),old_passed=expected,
                             rmse=float(rows_.last_rmse.median()),bias=float(rows_.last_bias.median()),
                             selected=item==chosen[name],initial_state_seed=(old_case_seed if split=="historical" else config()["seed"]["test"])))
            print(name,seed,split,rows[-1]["passed"],"/",len(rows_),flush=True)
    frame=pd.DataFrame(rows)
    atomic_csv(frame,target)
    return frame


def goal_expansion(skip=False):
    dest=OUT/"goal_expansion"
    if skip and (dest/"summary.csv").exists():
        return pd.read_csv(dest/"summary.csv")
    chosen,records=catalog()
    observations=[]
    for item in records:
        name,seed,goal=item["parent"],item["parent_seed"],item["goal"]
        vec=DummyVecEnv([lambda:CourseEnv("true",1701,name,"direct")])
        parent,expanded=initialize(item,vec,1701,config()["training"]["log_std"])
        probes=[]
        real=historical.get_raw
        observe=historical.VelocityEnv.observe

        def record(env):
            features=observe(env)
            if len(probes)<1200:
                probes.append(features.copy())
            return features

        # Record actual observations on the original parent's trajectories.
        trials=historical.fixed_trials("test",(goal,),4)
        with patch.object(historical.VelocityEnv,"observe",record):
            historical.evaluate(trials,"true",seed,actor=parent,legacy="Z-Star" if not goal else False)
        common=np.asarray(probes,dtype=np.float32)
        if len(common)<1000:
            raise ValueError(f"Too few physical observations for {name} seed {seed}")
        original=common[:,:item["observation_dim"]]
        before=real(parent,original)
        after=real(expanded,common)
        spread=np.abs(before-after)
        clipped=np.max(abs(np.clip(before,-1,1)-np.clip(after,-1,1)))
        if spread.max()>1e-6 or clipped>1e-6:
            raise ValueError(f"Actor expansion exceeds 1e-6: {name} seed {seed}")
        shifted=common.copy()
        shifted[:,33]=np.where(common[:,33]>=0.,-1.,1.)
        assert np.array_equal(after,real(expanded,shifted))
        dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/f"{name}_{seed}.npz",common=common,original=original,before=before,after=after)
        observations.append(dict(parent=name,parent_seed=seed,observations=len(common),input_before=original.shape[1],
            input_after=common.shape[1],max_abs=float(spread.max()),mean_abs=float(spread.mean()),
            clipped_max=float(clipped),parent_std=float(np.exp(item["log_std"])),
            new_std=float(np.exp(config()["training"]["log_std"])),selected=item==chosen[name]))
        if item==chosen[name]:
            folder=MODELS/"frozen_parents"/name
            folder.mkdir(parents=True,exist_ok=True)
            atomic_model(expanded,folder/"expanded_initial.zip")
            write_json(folder/"lineage.json",item)
        vec.close()
        print(name,seed,len(common),float(spread.max()),flush=True)
    frame=pd.DataFrame(observations)
    atomic_csv(frame,dest/"summary.csv")
    return frame


def inherited_goal_sensitivity():
    rows=[]
    for item in read(OUT/"parent_lineage.json")["candidates"]:
        if item["observation_dim"]!=34:
            continue
        parent=PPO.load(ROOT/item["path"],device="cpu")
        data=OUT/"goal_expansion"/(item["parent"]+"_"+str(item["parent_seed"])+".npz")
        with np.load(data) as archive:
            obs=archive["common"]
        center=historical.get_raw(parent,obs)
        for command in (-.20,-.10,0.,.10,.20):
            modified=obs.copy()
            modified[:,-1]=command/.20
            delta=historical.get_raw(parent,modified)-center
            rows.append(dict(parent=item["parent"],parent_seed=item["parent_seed"],target=command,
                             sample_count=len(obs),inherited_mean_change=float(delta.mean()),
                             inherited_max_change=float(abs(delta).max()),expanded_mean_change=0.))
    atomic_csv(pd.DataFrame(rows),OUT/"goal_expansion"/"inherited_target_column.csv")
