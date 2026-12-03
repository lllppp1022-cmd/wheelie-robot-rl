"""Render only logged MuJoCo poses with aligned measured telemetry."""
from dataclasses import dataclass

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from ..phase12_3.media import aligned_frame_indices, spark
from ..render import font


@dataclass
class Panel:
    model: object
    poses: np.ndarray
    log: pd.DataFrame
    label: str
    camera: str = "oblique"
    start: float = 0.
    end: float | None = None
    theatre: float | None = None

    def __post_init__(self):
        times = self.log.time.to_numpy(dtype=float)
        unique = np.r_[True, np.diff(times) > 1e-9]
        self.log = self.log[unique].reset_index(drop=True)
        self.poses = self.poses[unique]
        self.clock = self.log.time.to_numpy() - times[0]
        if len(self.poses) != len(self.log) or len(self.clock) < 2:
            raise ValueError("Replay needs at least two increasing simulation samples")
        self.end = self.clock[-1] if self.end is None else min(self.end, self.clock[-1])


def text_lines(row):
    ref = np.mean([row.wheel_ref_fl, row.wheel_ref_fr])
    enc = np.mean([row.wheel_speed_fl, row.wheel_speed_fr])
    torque = max(abs(row.wheel_torque_fl), abs(row.wheel_torque_fr), abs(row.wheel_torque_rl), abs(row.wheel_torque_rr))
    if "error" in row:
        estimated = row.get("estimated_velocity", np.nan)
        delayed = row.get("delayed_command", np.nan)
        motion_state = "tracking" if abs(row.error) <= max(.03, abs(row.target_velocity)*.20) else "outside tracking band"
        phase = "near-zero" if abs(row.actual_velocity) <= .05 else "moving"
        return (
            f"Time {row.time:6.2f} s    handover {row.handover_s:+.2f} s   {row.skill}",
            f"Goal {row.target_velocity:+.3f} v {row.actual_velocity:+.3f} est {estimated:+.3f} m/s",
            f"Error {row.error:+.3f}   rolling RMS {row.rolling_rmse:.3f} m/s",
            f"Pitch {row.pitch_deg:+.2f} deg   error {row.pitch_error:+.2f} deg",
            f"Rate {row.pitch_rate:+.2f} rad/s    roll {row.roll_deg:+.2f} deg",
            f"Command {row.command_linear:+.3f}   delayed {delayed:+.3f}",
            f"Ref {ref:+.2f}   wheel {enc:+.2f} rad/s   torque {torque:.2f} Nm",
            f"Front/rear {row.front_normal_force:.0f}/{row.rear_normal_force:.0f} N   gap {row.rear_gap*1000:+.1f} mm",
            f"World x {row.base_position_x:+.2f} m   net {row.net_distance:+.2f} m",
            f"Travel {row.travel_distance:.2f} m   {phase}   {motion_state}",
            f"{str(row.get('failure_reason', row.get('status', 'rolling')))[:34]}",
        )
    return (
        f"Simulation {row.time:6.2f} s    {row.skill}",
        f"Target {row.target_velocity:+.3f}   speed {row.actual_velocity:+.3f} m/s",
        f"Pitch {row.pitch_deg:+.2f} deg   rate {row.pitch_rate:+.2f} rad/s",
        f"Roll {row.roll_deg:+.2f} deg    yaw {row.yaw_deg:+.2f} deg",
        f"Command {row.command_linear:+.3f}    torque {torque:.2f} Nm",
        f"Wheel reference {ref:+.2f}   measured {enc:+.2f} rad/s",
        f"Front / rear load {row.front_normal_force:.0f} / {row.rear_normal_force:.0f} N",
        f"Slip ratio {row.max_slip:.2f}    rear gap {row.rear_gap*1000:+.1f} mm",
        f"{str(row.get('failure_reason', row.get('status', 'rolling')))[:32]}",
    )


def camera_for(panel):
    if panel.theatre is None:
        return panel.camera
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [panel.theatre, 0., .10]
    camera.azimuth = 118.
    camera.elevation = -21.
    camera.distance = 2.2
    return camera


def encode(name, title, panels, video_dir, figure_dir, gif=False, snapshot_s=2.):
    video_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    count = len(panels)
    if not count:
        raise ValueError("At least one real trajectory is required")
    overview = count > 2
    cols = 4 if overview else count
    rows = (count + cols - 1) // cols
    cell_w = 1280 // cols
    cell_h = 330 if overview else 660
    w, h = (cell_w - 10, 230) if overview else (cell_w - 14, 367) if count == 2 else (880, 475)
    writer = video_dir / (name + ".mp4")
    frames = np.arange(max(1, int(np.ceil(max(p.end - p.start for p in panels) * 25 - 1e-8)))) / 25.
    indices = [aligned_frame_indices(frames + p.start, p.clock) for p in panels]
    for p, ix in zip(panels, indices):
        ix[frames + p.start > p.end + 1e-8] = -1
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    renderers, datas, cameras = [], [], []
    thumbs = []
    try:
        for panel in panels:
            renderers.append(mj.Renderer(panel.model, width=w, height=h))
            datas.append(mj.MjData(panel.model))
            cameras.append(camera_for(panel))
        title_font, panel_font, body_font = font(25), font(15), font(14)
        with imageio.get_writer(writer, fps=25, codec="libx264", quality=7, macro_block_size=1,
                                pixelformat="yuv420p", ffmpeg_params=["-preset", "ultrafast"]) as stream:
            for k, t in enumerate(frames):
                canvas = Image.new("RGB", (1280, 720), "#142c42")
                draw = ImageDraw.Draw(canvas)
                draw.text((16, 11), f"{title}  |  {t:6.2f} s playback", font=title_font, fill="#f5faff")
                for i, (panel, ids, renderer, data, camera) in enumerate(zip(panels, indices, renderers, datas, cameras)):
                    x, y = i % cols * cell_w + 6, i // cols * cell_h + 52
                    j = ids[k]
                    draw.text((x + 4, y), panel.label, font=panel_font, fill="#d2e8f8")
                    if j < 0:
                        draw.text((x + 15, y + 105), f"End {panel.end:.2f} s", font=panel_font, fill="white")
                        reason = panel.log.iloc[-1].get("failure_reason", panel.log.iloc[-1].get("status", "recorded end"))
                        draw.text((x + 15, y + 130), str(reason), font=body_font, fill="#d2e8f8")
                        continue
                    data.qpos[:] = panel.poses[j]
                    mj.mj_forward(panel.model, data)
                    active_camera = "fixed_side" if panel.theatre is None and panel.clock[j] < 7.5 else camera
                    renderer.update_scene(data, camera=active_camera, scene_option=options)
                    canvas.paste(Image.fromarray(renderer.render()), (x, y + 22))
                    row = panel.log.iloc[j]
                    lines = text_lines(row)
                    if overview:
                        lines = (lines[0], lines[1], lines[6])
                    for m, line in enumerate(lines):
                        xx = x + 894 if count == 1 else x + 4
                        yy = y + 32 if count == 1 else y + 28 + h
                        draw.text((xx, yy + m * (24 if count == 1 else 17)), line, font=body_font, fill="#e8f5ff")
                    if count == 1:
                        tail = panel.log.iloc[max(0,j-240):j+1]
                        for n, (key, label, limit) in enumerate((
                            ("target_velocity", "Target and actual velocity", (-.32,.32)),
                            ("pitch_deg", "Pitch", (0,43)),
                            ("base_position_x", "World longitudinal position", (-2,3)),
                        )):
                            xx = 20 + n*420
                            draw.text((xx, 558), label, font=body_font, fill="#def0fc")
                            draw.rectangle((xx, 578, xx+394, 679), fill="#25465c")
                            spark(draw, xx, 578, 394, 101, tail.time, tail[key], "#82dce2", limit)
                            if n == 0:
                                spark(draw, xx, 578, 394, 101, tail.time, tail.actual_velocity, "#f7b16f", limit)
                stream.append_data(np.asarray(canvas))
                if k in (min(int(25*snapshot_s), len(frames)-1), len(frames)-1):
                    ending = "_end" if k == len(frames)-1 else ""
                    canvas.save(figure_dir / (name + ending + ".png"))
                if gif and k % 5 == 0 and k < 275:
                    thumbs.append(canvas.resize((640, 360)).quantize(128))
        if thumbs:
            thumbs[0].save(video_dir / (name + ".gif"), save_all=True, append_images=thumbs[1:], duration=200, loop=0)
        timeline = {"playback_s": frames}
        for i, (panel, ids) in enumerate(zip(panels, indices)):
            timeline[f"log_index_{i}"] = ids
            timeline[f"log_time_{i}"] = np.where(ids >= 0, panel.log.time.iloc[np.maximum(ids, 0)].to_numpy(), np.nan)
        pd.DataFrame(timeline).to_csv(video_dir / (name + "_frames.csv"), index=False)
    finally:
        for renderer in renderers:
            renderer.close()
    print(f"Rendered {name} {len(frames)} frames", flush=True)
    return {"file": writer.name, "fps": 25, "frames": len(frames), "dimensions": [1280, 720],
            "duration_s": len(frames) / 25, "panels": [p.label for p in panels]}
