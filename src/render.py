"""Re-render logged integrated states in MuJoCo with matching per-step telemetry."""
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .experiments import write_json
from .model import model_xml, WHEELS

VIDEOS = {
    "robot_overview": ("static_3d", "oblique"),
    "four_wheel_driving": ("3d_forward", "side"),
    "forward_reverse": ("ground", "side"),
    "wheel_contact_comparison": ("air", "side"),
    "equilibrium_configuration": ("equilibrium", "side"),
    "free_balancing_response": ("free_-3", "side"),
    "feedback_balance_feasibility": ("feedback_+3", "side"),
    "dynamic_wheelie_feasibility": ("wheelie_capture", "side"),
    "wheelie_open_loop_failure": ("wheelie_limit_6", "side"),
    "passive_landing": ("landing_2ms", "side"),
    "three_dimensional_driving": ("3d_turn", "tracking"),
    "three_dimensional_capture": ("wheelie_capture_3d", "tracking"),
}


def frame_indices(time, fps):
    duration = time[-1] - time[0]
    clocks = time[0] + np.arange(max(1, int(np.ceil(duration*fps-1e-8)))) / fps
    right = np.clip(np.searchsorted(time, clocks), 1, len(time)-1)
    return clocks, np.where(abs(time[right-1]-clocks) <= abs(time[right]-clocks), right-1, right)


def font(size):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def overlay(frame, row, mode):
    im = Image.fromarray(frame)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, im.width, 108), fill="#142638")
    draw.text((32, 15), f"Wheelie Robot RL  |  {mode}", font=font(27), fill="#f2f7fb")
    speed = np.mean([row[f"wheel_speed_{n}"] for n in WHEELS[:2]])
    rear = np.mean([row[f"wheel_speed_{n}"] for n in WHEELS[2:]])
    draw.text((32, 56), f"t {row.time:5.2f} s   |   Pitch {row.pitch_deg:+6.2f} deg   |   "
              f"Rate {np.degrees(row.pitch_rate):+6.1f} deg/s   |   Base vx {row.base_velocity_x:+5.2f} m/s",
              font=font(23), fill="#d7e7f3")
    draw.rectangle((0, im.height-82, im.width, im.height), fill="#142638")
    draw.text((32, im.height-74), f"Axle normal loads   Front {row.front_normal_force:6.1f} N   Rear {row.rear_normal_force:6.1f} N"
              f"   |   {row.contact_mode.replace('_',' ')}", font=font(23), fill="#ffffff")
    draw.text((32, im.height-40), f"Wheel speeds   Front {speed:+6.2f} rad/s   Rear {rear:+6.2f} rad/s"
              f"   |   Rear clearance {row.rear_gap*1000:+6.1f} mm", font=font(20), fill="#d7e7f3")
    return im


class Replay:
    def __init__(self, folder, name, width, height):
        self.info = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        self.log_path = folder / f"{name}.csv"
        self.log = pd.read_csv(self.log_path)
        with np.load(folder / f"{name}.npz", allow_pickle=False) as data:
            self.time, self.qpos, self.qvel = data["time"], data["qpos"], data["qvel"]
        if not np.allclose(self.time, self.log.time, atol=1e-8, rtol=0):
            raise ValueError(f"Replay and CSV times disagree for {name}")
        info = self.info
        xml = model_xml(info["robot_parameters"], info["drive"], info["model"], info["fixture"])
        if hashlib.sha256(xml.encode()).hexdigest() != info["model_sha256"]:
            raise ValueError(f"Replay model no longer matches {name}")
        self.model = mj.MjModel.from_xml_string(xml)
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, height=height, width=width)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3] = 0
        self.opt.sitegroup[0] = 0

    def render(self, i, camera, collision=False, telemetry=True, cutaway=False):
        # These assignments are replay-only. An experiment is never integrated here.
        self.data.time = self.time[i]
        self.data.qpos[:] = self.qpos[i]
        self.data.qvel[:] = self.qvel[i]
        mj.mj_forward(self.model, self.data)
        self.opt.geomgroup[2] = not collision
        self.opt.geomgroup[3] = collision
        self.model.geom_rgba[self.model.geom_group == 3, 3] = float(collision)
        self.renderer.update_scene(self.data, camera=camera, scene_option=self.opt)
        if cutaway:
            body_geoms = {self.model.geom(name).id for name in ("body_hull_visual", "ballast_hull_visual")}
            for i_geom in range(self.renderer.scene.ngeom):
                item = self.renderer.scene.geoms[i_geom]
                if item.objtype == mj.mjtObj.mjOBJ_GEOM and item.objid in body_geoms:
                    item.rgba[3] = .14
                    item.transparent = 1
                if item.objtype == mj.mjtObj.mjOBJ_SITE and item.objid == self.model.site("com").id:
                    item.emission = .95
        pixels = self.renderer.render()
        return overlay(pixels, self.log.iloc[i], self.info["controller"]) if telemetry else Image.fromarray(pixels)

    def close(self):
        self.renderer.close()


def render_media(phase, media, fps=25, quick=False):
    logs = phase / "experiments"
    videos = media / "videos/phase12_1"
    figures = media / "figures/phase12_1"
    videos.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    names = {"quick_smoke": ("quick", "side")} if quick else VIDEOS
    manifest = []
    for name, (case, camera) in names.items():
        if not (logs / f"{case}.npz").exists():
            continue
        replay = Replay(logs, case, width=1280, height=720)
        frame_clock, indices = frame_indices(replay.time, fps)
        path = videos / f"{name}.mp4"
        make_gif = name in ("dynamic_wheelie_feasibility", "passive_landing", "quick_smoke")
        gifs = []
        if name == "wheel_contact_comparison":
            ground = Replay(logs, "ground", width=640, height=360)
            air = Replay(logs, "air", width=640, height=360)
        try:
            with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, pixelformat="yuv420p",
                                    ffmpeg_log_level="error", macro_block_size=1) as writer:
                for frame_no, log_index in enumerate(indices):
                    if name == "robot_overview":
                        views = ("oblique", "fixed_side", "front", "top")
                        camera = views[min(3, frame_no*4 // len(indices))]
                    if name == "wheel_contact_comparison":
                        image = Image.new("RGB", (1280, 720), "#142638")
                        for x, view, label in ((0, air, "Fixed chassis / air"), (640, ground, "Free chassis / ground")):
                            image.paste(view.render(log_index, camera, telemetry=False), (x, 170))
                            draw = ImageDraw.Draw(image)
                            row = view.log.iloc[log_index]
                            wheel_mean = np.mean([row[f"wheel_speed_{n}"] for n in WHEELS])
                            draw.text((x+28, 112), label, font=font(32), fill="white")
                            draw.text((x+28, 560), f"Mean speed {wheel_mean:+.2f} rad/s", font=font(28), fill="white")
                            draw.text((x+28, 612), f"Axle loads {row.front_normal_force:.1f} / {row.rear_normal_force:.1f} N",
                                      font=font(24), fill="white")
                        draw.text((28, 28), f"Identical command    t = {row.time:.2f} s    u = {row.command_linear:+.2f}",
                                  font=font(34), fill="white")
                    else:
                        image = replay.render(log_index, camera)
                    writer.append_data(np.asarray(image))
                    if make_gif and frame_no % (5 if not quick else 2) == 0:
                        gifs.append(image.resize((576, 324)).quantize(96))
            if len(gifs) > 1:
                gifs[0].save(videos / f"{name}.gif", save_all=True, append_images=gifs[1:], loop=0,
                             duration=round(1000/fps)*(5 if not quick else 2), disposal=2)
            if name == "robot_overview":
                variants = (("side", "fixed_side", False), ("front", "front", False), ("top", "top", False),
                            ("oblique", "oblique", False), ("collision", "oblique", True))
                for label, angle, collision in variants:
                    replay.render(0, angle, collision=collision, telemetry=False).save(figures / f"robot_{label}.png")
                replay.render(0, "oblique", telemetry=False, cutaway=True).save(figures / "robot_com.png")
            if name in ("equilibrium_configuration", "passive_landing", "feedback_balance_feasibility"):
                replay.render(indices[min(len(indices)-1, fps//2)], camera).save(figures / f"{name}_snapshot.png")
            if name == "dynamic_wheelie_feasibility":
                switch_tick = replay.info["input_parameters"]["switch_tick"]
                switch_time = switch_tick * replay.info["robot_parameters"]["control_dt"]
                samples = [0., .16, .30, switch_time, switch_time+.4, switch_time+1.6]
                frames = [replay.render(int(np.argmin(abs(replay.time-t))), "side") for t in samples]
                grid = Image.new("RGB", (1920, 720), "#142638")
                for j, pic in enumerate(frames):
                    grid.paste(pic.resize((640, 360)), (j%3*640, j//3*360))
                grid.save(figures / "wheelie_keyframes.png")
            pd.DataFrame(dict(video_time_s=frame_clock, log_index=indices, simulation_time_s=replay.time[indices])).to_csv(
                videos / f"{name}_frames.csv", index=False)
            manifest.append(dict(file=path.name, simulation_s=replay.info["simulation_seconds"], playback_s=len(indices)/fps,
                                 frames=len(indices), fps=fps, resolution=[1280,720], initial=replay.info["initial"],
                                 model=replay.info["robot"], model_variant=replay.info["model"], controller=replay.info["controller"],
                                 csv=str(replay.log_path.resolve()), secondary_csv=str((logs/"ground.csv").resolve())
                                 if name == "wheel_contact_comparison" else None,
                                 max_frame_log_error_s=float(abs(frame_clock-replay.time[indices]).max())))
        finally:
            replay.close()
            if name == "wheel_contact_comparison":
                ground.close()
                air.close()
        print(f"{name}: {len(indices)} frames @ {fps} FPS", flush=True)
    write_json(videos / ("quick_manifest.json" if quick else "manifest.json"), manifest)
