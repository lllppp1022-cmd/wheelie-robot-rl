"""Measured MuJoCo replay films for the registered conditioned-control study."""
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch

from ..render import font
from ..phase12_3.media import aligned_frame_indices
from ..phase12_5a.replay import camera_for
from ..phase12_5ar import media as previous
from ..phase12_5ar.common import Z_STAR, evaluator
from ..phase12_5ar.control import Program
from ..phase12_5ar.evaluation import I, Trial, evaluate
from .common import GOALS, GROUPS, MEDIA, MODELS, OUT, PARENT_GOAL, ROOT, SEEDS, digest, read, write_json
from .evaluation import enrich, fixed_cases, task
from .parents import source
from .probe import candidate

FIGURES = OUT / "figures"
MANIFEST = MEDIA / "manifest.json"
CATEGORIES = {
    1:"Three original parent policies", 2:"Direct and progressive courses",
    3:"Training checkpoints", 4:"Parent goal retention", 5:"One actor at five commands",
    6:"Continuous speed changes", 7:"Reversal and braking", 8:"Three continuation seeds",
    9:"V1 / V2 / True transfer", 10:"Zero-speed and tracking handover",
    11:"Independent 60-second program", 12:"Natural full-task control",
    13:"Independent classical reference and PPO", 14:"Spatial and force evaluation",
    15:"Observed failure cases"
}


def trained(path, name=None):
    run = read(path)
    ck = path.parent / (name or "validation_best.zip")
    steps = run["best_at"] if name is None else 0 if name == "initial.zip" else int(ck.stem)
    return dict(checkpoint=str(ck), parent=run["parent"], parent_seed=run["lineage"]["parent_seed"],
                seed=run["seed"], course=run["course"], training_backend=run["domain"], steps=steps,
                group=run["group"], controller="ppo", legacy=False)


def original(name):
    r = source(name)
    return dict(checkpoint=str(ROOT/r["path"]), parent=name, parent_seed=r["parent_seed"], seed=None,
                course="fixed goal", training_backend="true", steps=r["selected_steps"], group=name,
                controller="ppo", legacy="Z-Star" if name=="Z-Star" else False)


def classical():
    return dict(checkpoint=None, parent="feedback", parent_seed=None, seed=None, course="classical",
                training_backend=None, steps=None, group="RollingFeedback", controller="reference", legacy=False)


def capture(name, trial, policy, simulation_seed=2026, layout="planar", condition="nominal", endpoint=None):
    checkpoint = Path(policy["checkpoint"]) if policy["checkpoint"] else None
    model = evaluator(checkpoint) if checkpoint else None
    result = evaluate([trial], "true", simulation_seed, actor=model, legacy=policy["legacy"],
                      source=checkpoint, controller=policy["controller"], layout=layout, condition=condition,
                      zpolicy=evaluator(Z_STAR) if trial.mode=="C" else None, video_case=0)
    rows, _, arrays, _, switches, video, robot = enrich(result,[trial])
    if len(video)<2:
        raise RuntimeError(f"Trace {name} has fewer than two measured simulation states")
    trace = pd.DataFrame([item[0] for item in video])
    raw = arrays[0]
    # Time is the join key because the natural four-wheel prefix has its own length.
    clock = np.rint(trace.time.to_numpy()*1e5).astype(np.int64)
    if len(raw):
        keys = np.rint(raw[:,I["time"]].astype(np.float64)*1e5).astype(np.int64)
        for source_name, column in (("raw_action","ppo_action"),("goal","target_velocity"),
                                    ("delayed","delayed_command"),("estimated","estimated_velocity")):
            aligned = pd.Series(raw[:,I[source_name]],index=keys).reindex(clock).to_numpy()
            existing = trace.get(column, pd.Series(np.nan,index=trace.index)).to_numpy()
            trace[column] = np.where(np.isnan(aligned),existing,aligned)
    velocity = trace.base_velocity_x*np.cos(np.radians(trace.yaw_deg))+trace.base_velocity_y*np.sin(np.radians(trace.yaw_deg))
    trace["actual_velocity"] = trace.get("actual_velocity",velocity).fillna(velocity)
    if not len(raw):
        trace["ppo_action"] = np.nan
        trace["delayed_command"] = np.nan
    if trial.program.name == "fixed":
        trace.loc[0,"target_velocity"] = trial.target
    qualification = str(rows.iloc[0].reason)
    if not rows.iloc[0].passed and qualification=="time_limit":
        qualification = "support threshold" if not rows.iloc[0].strict else "tracking / segment threshold"
    trace["failure_reason"] = trace.get("failure_reason",pd.Series("running",index=trace.index)).fillna("running")
    trace.loc[trace.index[-1],"failure_reason"] = "passed" if rows.iloc[0].passed else qualification
    meta = dict(policy, simulation_seed=simulation_seed, domain="true", layout=layout, condition=condition,
                actor_sha=digest(checkpoint) if checkpoint else None, initial_state=asdict(trial.start),
                knots=trial.program.knots, ramp=trial.program.ramp, program=trial.program.name,
                outcome=qualification, passed=bool(rows.iloc[0].passed), full_trial_duration_s=trial.seconds,
                episode_ticks=int(rows.iloc[0].ticks), switches=switches.to_dict("records"),
                phase_handover=(float(rows.iloc[0].handover_t) if pd.notna(rows.iloc[0].handover_t) else 0.))
    # Reuse only the historical alignment/writer with the new phase output directory.
    with patch.object(previous,"OUT",OUT):
        panel, meta = previous.write_panel(name,trace,np.asarray([v[1] for v in video]),robot.model,
                                            policy["group"],meta,endpoint)
    panel.log["skill"] = panel.log.skill.replace({"velocity":policy["group"],"Velocity":policy["group"]})
    meta["trace_sha256"] = digest(Path(meta["trace"]))
    meta["pose_sha256"] = digest(Path(meta["poses"]))
    return panel,meta


def format_num(x, fmt):
    return format(x,fmt) if pd.notna(x) else "--"


def overlay(row, meta):
    ref = (row.wheel_ref_fl+row.wheel_ref_fr)/2
    wheel = (row.wheel_speed_fl+row.wheel_speed_fr)/2
    torque = max(abs(row.get("wheel_torque_"+name,0.)) for name in ("fl","fr","rl","rr"))
    band = "in band" if abs(row.error) <= max(.03, abs(row.target_velocity)*.20) else "outside band"
    role = "PPO" if meta["controller"]=="ppo" else "Ref"
    return (
        f"Parent {meta['parent']} / {meta['parent_seed'] or '--'}    Course {meta['course']}",
        f"Cont. seed {meta['seed'] or '--'}    Steps {meta['steps'] if meta['steps'] is not None else '--'}",
        f"Train {meta['training_backend'] or '--'}  /  Test {meta['domain']}    Skill {row.skill}",
        f"Sim {row.time:6.2f} s    Goal {row.target_velocity:+.2f}    v {row.actual_velocity:+.3f} m/s",
        f"Est {format_num(row.get('estimated_velocity'),'+.3f')}    Error {row.error:+.3f} m/s   {band}",
        f"Pitch {row.pitch_deg:+.1f} deg    Rate {row.pitch_rate:+.2f} rad/s",
        f"{role} action {format_num(row.get('ppo_action'),'+.3f')}    Delay {format_num(row.get('delayed_command'),'+.3f')}",
        f"Ref / wheel {ref:+.2f}/{wheel:+.2f} rad/s    Torque {torque:.2f} Nm",
        f"F front/rear {row.front_normal_force:.0f}/{row.rear_normal_force:.0f} N    Net {row.net_distance:+.2f} m",
        f"Status {row.failure_reason}   |   End: {meta['outcome']}",
    )


def encode(name, category, title, records, gif=False, snapshot=4.):
    MEDIA.mkdir(exist_ok=True,parents=True)
    FIGURES.mkdir(exist_ok=True,parents=True)
    n = len(records)
    cols = min(n,3)
    rows = (n+cols-1)//cols
    cw,ch = 1280//cols,670//rows
    viewport_h = 144 if rows>1 else 328
    render_w = min(cw-10,820)
    title_font, label_font, body_font = font(24),font(16 if rows==1 else 14),font(16 if rows==1 else 12)
    panels = [r[0] for r in records]
    times = np.arange(max(1,int(np.ceil(max(p.end for p in panels)*25-1e-8))))/25
    indices = [aligned_frame_indices(times,p.clock) for p in panels]
    for ix,p in zip(indices,panels):
        ix[times>p.end+1e-8] = -1
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    # Equal scale across all panels, fitted to the recorded interval using one
    # camera fixed in world coordinates for the entire movie.
    movement = np.concatenate([p.log.loc[p.clock<=p.end,"base_position_x"].to_numpy() for p in panels])
    mid = float((movement.min()+movement.max())/2)
    distance = max(1.25,(float(np.ptp(movement))+.65)*viewport_h/render_w*1.45)
    cameras, renderers, data, thumbs = [],[],[],[]
    scene_cache = [None] * len(panels)
    frame_file = MEDIA/(name+"_frames.csv")
    temporary = MEDIA/(name+".tmp.mp4")
    output = MEDIA/(name+".mp4")
    try:
        for p in panels:
            p.theatre = mid
            cam = camera_for(p)
            cam.distance = distance
            cam.elevation = -14.
            cam.azimuth = 90.
            cameras.append(cam)
            renderers.append(mj.Renderer(p.model,width=render_w,height=viewport_h))
            data.append(mj.MjData(p.model))
        with imageio.get_writer(temporary,fps=25,codec="libx264",quality=7,macro_block_size=1,
                                pixelformat="yuv420p",ffmpeg_params=["-preset","ultrafast","-threads","2"]) as writer:
            for k,t in enumerate(times):
                canvas = Image.new("RGB",(1280,720),"#142c42")
                draw = ImageDraw.Draw(canvas)
                draw.text((13,6),f"{title}  |  {t:05.2f} s",font=title_font,fill="#f5faff")
                for i,(p,meta) in enumerate(records):
                    x = (i%cols)*cw+5
                    y = (i//cols)*ch+42
                    j = indices[i][k]
                    draw.text((x+2,y),p.label,font=label_font,fill="#91e4e7")
                    if j<0:
                        draw.text((x+5,y+62),f"Episode ended at {p.end:.2f} s",font=body_font,fill="white")
                        draw.text((x+5,y+90),meta["outcome"],font=body_font,fill="white")
                        continue
                    dat,renderer = data[i],renderers[i]
                    dat.qpos[:] = p.poses[j]
                    mj.mj_forward(p.model,dat)
                    renderer.update_scene(dat,camera=cameras[i],scene_option=options)
                    scene_cache[i]=Image.fromarray(renderer.render())
                    canvas.paste(scene_cache[i],(x,y+22))
                    row = p.log.iloc[j]
                    left = x+render_w+14 if n==1 else x+3
                    top = y+23 if n==1 else y+viewport_h+26
                    spacing = 24 if n==1 else 20 if rows==1 else 15
                    for m,line in enumerate(overlay(row,meta)):
                        draw.text((left,top+m*spacing),line,font=body_font,fill="#eaf4fc")
                    if n==1:
                        plots(draw,p,j,y+viewport_h+44)
                writer.append_data(np.asarray(canvas))
                if k==min(round(snapshot*25),len(times)-1):
                    canvas.save(FIGURES/(name+".png"))
                if k==len(times)-1:
                    canvas.save(FIGURES/(name+"_end.png"))
                if gif and k%5==0 and k<200:
                    thumbs.append(canvas.resize((640,360)).quantize(128))
        temporary.replace(output)
    finally:
        for renderer in renderers:
            renderer.close()
    if thumbs:
        thumbs[0].save(MEDIA/(name+".gif"),save_all=True,append_images=thumbs[1:],duration=200,loop=0)
    clock = {"playback_s":times}
    for i,(p,ix) in enumerate(zip(panels,indices)):
        clock[f"log_index_{i}"]=ix
        clock[f"log_time_{i}"]=np.where(ix>=0,p.log.time.iloc[np.maximum(ix,0)].to_numpy(),np.nan)
    pd.DataFrame(clock).to_csv(frame_file,index=False)
    return dict(category=category,status="RENDERED",file=output.name,sha256=digest(output),title=title,
                dimensions=[1280,720],fps=25,frames=len(times),duration_s=len(times)/25,
                frame_index=str(frame_file),snapshot=str(FIGURES/(name+".png")),panels=[p.label for p in panels],
                sources=[m for _,m in records],camera=dict(mode="world_fixed",x=mid,distance=distance),
                playback="One movie second equals one simulation second. Panel clocks share a physical reset.")


def plots(draw, p, j, y):
    from ..phase12_3.media import spark
    tail = p.log.iloc[max(0,j-600):j+1]
    for n,(key,label,limits) in enumerate((("target_velocity","Command and measured speed (m/s)",(-.35,.35)),
                                ("pitch_deg","Pitch (deg)",(0,45)),("base_position_x","World x (m)",None))):
        x = 18+n*417
        if limits is None:
            series=p.log[key]
            limits=(float(series.min())-.05,float(series.max())+.05)
        draw.text((x,y),label,font=font(14),fill="#eaf4fc")
        draw.rectangle((x,y+28,x+395,y+152),fill="#28465c")
        if len(tail)>1:
            spark(draw,x,y+28,395,124,tail.time,tail[key],"#7fdcdf",limits)
            if n==0:
                spark(draw,x,y+28,395,124,tail.time,tail.actual_velocity,"#ffbe84",limits)


def render(skip=True):
    torch.set_num_threads(1)
    registered=read(MANIFEST,{"videos":[]})
    videos={entry["category"]:entry for entry in registered["videos"]}
    def movie(i,items):
        known=videos.get(i,{})
        if skip and known.get("status")=="RENDERED" and (MEDIA/known["file"]).is_file():
            return
        name=f"r2_{i:02d}"
        records=[capture(f"{name}_{j}",trial,policy,endpoint=end) for j,(trial,policy,end) in enumerate(items)]
        videos[i]=encode(name,i,CATEGORIES[i],records,gif=i==1)
        write_json(MANIFEST,{"videos":[videos[k] for k in sorted(videos)]})
    def fixed_trial(g):
        return fixed_cases("diagnostic",[g],1,60.,initial="rest")[0]
    movie(1,[(fixed_trial(g),original(p),12.) for p,g in PARENT_GOAL.items()])
    info=candidate()
    if not info or info["mode"]!="formal":
        return
    path=Path(info["path"])
    policy=trained(path)
    name,sid=info["group"],info["seed"]
    same_parent=[g for g,v in GROUPS.items() if v[0]==policy["parent"]]
    def other(g,s):
        return trained(MODELS/"formal"/g/str(s)/"run.json")
    e=task("test","E",1)[0]
    change=task("test","D",1)[0]
    movie(2,[(change,other(g,sid),16.) for g in same_parent])
    movie(3,[(fixed_trial(.2),trained(path,n),12.) for n in ("initial.zip","262144.zip","524288.zip")])
    g=PARENT_GOAL[policy["parent"]]
    movie(4,[(fixed_trial(g),p,12.) for p in (original(policy["parent"]),policy)])
    movie(5,[(fixed_trial(g),policy,12.) for g in GOALS])
    movie(6,[(task("test","C",1)[j],policy,None) for j in (0,3)])
    movie(7,[(task("test","D",1)[j],policy,None) for j in (0,1)])
    movie(8,[(change,other(name,s),20.) for s in SEEDS])
    movie(11,[(e,policy,None)])
    movie(13,[(change,p,None) for p in (classical(),policy)])
    if not (OUT/"independent_full_task"/"episodes.csv").exists():
        return
    frame=pd.read_csv(OUT/"independent_full_task"/"episodes.csv")
    failed=frame[frame.group.eq(name)&frame.training_seed.eq(sid)&~frame.passed]
    if len(failed):
        movie(15,[(task("test","E")[int(failed.iloc[0]["case"])],policy,None)])
    if read(OUT/"qualified_velocity.json",{}).get("group"):
        movie(10,[(task("test","F",1)[0],policy,22.)])
        movie(12,[(task("test","F",1)[0],policy,None)])
    for i in CATEGORIES:
        if i not in videos:
            videos[i]=dict(category=i,title=CATEGORIES[i],status="NOT RUN",reason="No rendered qualifying trajectory for this category.")
    write_json(MANIFEST,{"videos":[videos[k] for k in sorted(videos)]})
