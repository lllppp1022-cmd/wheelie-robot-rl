"""Build independent terrain MJCF while retaining the frozen robot bodies and actuators."""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import product
import struct
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter

from ..model import ROOT, load_config
from ..phase12_5a.common import digest, write_json

OUT = ROOT / "results/phase12_5a_terrain"
SCENES = ROOT / "terrains"
CONFIG = ROOT / "configs/phase12_5a_terrain/protocol.yaml"
BASE = {"planar": ROOT / "assets/mjcf/wheelie_robot_planar.xml",
        "3d": ROOT / "assets/mjcf/wheelie_robot_3d.xml"}
SURFACE_GROUP = 0


@lru_cache
def protocol():
    return load_config(CONFIG)


@dataclass(frozen=True)
class Terrain:
    kind: str
    difficulty: str = "basic"
    seed: int = 125071
    split: str = "development"
    height: float = 0.
    length: float = .8
    angle: float = 0.
    friction: float = .9
    max_slope: float = 12.
    direction: int = 1
    offset: float = 0.

    def __post_init__(self):
        if self.kind not in protocol()["category"] or self.split not in ("development", "heldout"):
            raise ValueError("Unknown terrain kind or split")
        if self.direction not in (-1, 1) or self.length <= 0 or self.height < 0 or not 0 < self.friction <= .9:
            raise ValueError("Invalid terrain parameters")

    @property
    def start(self):
        return protocol()["start"] + self.offset

    @property
    def finish(self):
        if self.kind == "T1":
            return self.start + 2.2
        if self.kind in ("T2", "T5"):
            return self.start + protocol()["finish"] - protocol()["start"]
        return self.start + self.length

    @property
    def key(self):
        return (f"{self.kind}_{self.difficulty}_{self.seed}_{self.height:.4f}_{self.length:.3f}_"
                f"{self.angle:+.1f}_{self.friction:.2f}_{self.max_slope:.1f}_{self.direction:+d}_{self.offset:.2f}")


def catalog(full=True, split="development"):
    cfg = protocol()
    seeds = cfg[f"{split}_seeds"]
    if split == "heldout":
        # Different location or geometry in every held-out entry. These files
        # are generated but never sampled to choose development difficulty.
        profiles = [
            Terrain("T0"), Terrain("T1", angle=4), Terrain("T2", height=.012, length=.71),
            Terrain("T3", height=.023, length=.26), Terrain("T4", height=.013, length=.24),
            Terrain("T5", height=.013, length=.17, max_slope=13), Terrain("T6", friction=.48, length=.93),
        ]
        return [replace(base, split=split, seed=seed, difficulty=dif, offset=offset, direction=sign,
                        angle=base.angle * scale * sign, height=base.height * scale,
                        friction=.9 - (.9 - base.friction) * min(scale, 1.5))
                for base, (seed, dif, scale, offset, sign) in product(profiles, zip(
                    seeds, ("basic", "medium", "boundary"), (.63, 1.0, 1.9), (.06, .18, .29), (1, -1, 1)))]
    rows = [Terrain("T0")]
    settings = cfg["category"]
    for a in settings["T1"]["angles"]:
        if full or abs(a) == 5:
            rows.append(Terrain("T1", "boundary" if abs(a) >= 15 else "medium" if abs(a) == 10 else "basic",
                                angle=a))
    for key in ("T2", "T3", "T4", "T5"):
        config = settings[key]
        variations = list(product(config["heights"], config["lengths"], seeds if key == "T5" else seeds[:1]))
        if not full:
            variations = variations[:1] + variations[len(variations) // 2:len(variations) // 2 + 1] + variations[-1:]
        for height, length, seed in variations:
            i = config["heights"].index(height)
            rows.append(Terrain(key, "boundary" if i >= 3 else "medium" if i == 2 else "basic", seed=seed,
                                height=height, length=length,
                                max_slope=config["local_slope_deg"][min(i, 2)] if key == "T5" else 12.))
    for friction, length in product(settings["T6"]["friction"], settings["T6"]["lengths"]):
        rows.append(Terrain("T6", "boundary" if friction < .3 else "basic", friction=friction, length=length))
    return rows


def profile(case):
    cfg = protocol()
    x0, x1 = cfg["domain_x"]
    if case.direction == -1:
        x0, x1 = -x1, -x0
    x = np.linspace(x0, x1, 401)
    y = np.linspace(-cfg["width"] / 2, cfg["width"] / 2, 41 if case.kind == "T5" else 2)
    rel = case.direction * x - case.start
    length = case.finish - case.start
    if case.kind == "T1":
        # Integrate a trapezoidal slope so both transitions are tangent to flat.
        shoulder = .22
        a = np.clip(rel, 0., shoulder)
        b = np.clip(rel - shoulder, 0., length - 2 * shoulder)
        c = np.clip(rel - length + shoulder, 0., shoulder)
        heights = (a * a / (2 * shoulder) + b + c - c * c / (2 * shoulder)) * np.tan(np.radians(case.angle))
    elif case.kind == "T2":
        envelope = np.minimum(np.clip(rel / .24, 0., 1.), np.clip((length - rel) / .24, 0., 1.))
        heights = case.height * np.sin(2 * np.pi * rel / case.length) * np.sin(np.pi / 2 * envelope) ** 2
    elif case.kind == "T3":
        local = np.clip(rel / case.length, 0., 1.)
        heights = case.height * np.sin(np.pi * local) ** 2
    elif case.kind == "T5":
        rng = np.random.default_rng(case.seed)
        heights = gaussian_filter(rng.normal(size=(len(y), len(x))),
                                  (case.length / (y[1] - y[0]), case.length / (x[1] - x[0])), mode="reflect")
        taper = np.maximum(0., np.minimum(1., np.minimum(rel / .3, (length - rel) / .3)))
        heights *= np.sin(np.pi / 2 * taper[None, :]) ** 2
        heights *= case.height / max(np.max(abs(heights)), 1e-12)
        gy, gx = np.gradient(heights, y, x)
        slope = np.max(np.hypot(gx, gy))
        heights *= min(1., np.tan(np.radians(case.max_slope)) / max(slope, 1e-12))
        return x, y, heights
    else:
        heights = np.zeros_like(x)
    return x, y, np.repeat(heights[None, :], len(y), axis=0)


def scene_path(case, layout, directory=SCENES):
    return directory / case.split / case.kind / case.key / f"{layout}.xml"


def ground_geom(parent, name, **geom):
    attrs = dict(name=name, contype="1", conaffinity="2", material="floor", group=str(SURFACE_GROUP))
    attrs.update({key: str(value) for key, value in geom.items()})
    return ET.SubElement(parent, "geom", attrs)


def build(case, layout, directory=SCENES):
    path = scene_path(case, layout, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    frozen = ET.parse(BASE[layout])
    root = frozen.getroot()
    root.set("model", f"wr20_{case.kind}_{layout}")
    world = root.find("worldbody")
    ground = world.find("geom[@name='ground']")
    x, y, z = profile(case)
    if case.kind in ("T1", "T2", "T3", "T5"):
        world.remove(ground)
        lo, hi = float(z.min()), float(z.max())
        if hi - lo < 1e-6:
            raise ValueError("Degenerate heightfield")
        data_name = "elevation.bin"
        binary = struct.pack("<ii", *z.shape) + z.astype("<f4").tobytes(order="C")
        (path.parent / data_name).write_bytes(binary)
        ET.SubElement(root.find("asset"), "hfield", name="terrain_elevation", file=data_name,
                      size=f"{(x[-1]-x[0])/2} {max(abs(y))} {hi-lo} .25")
        ground_geom(world, "ground", type="hfield", hfield="terrain_elevation", pos=f"{(x[-1]+x[0])/2} 0 {lo}")
    elif case.kind == "T4":
        ground_geom(world, "ground_step", type="box",
                    pos=f"{case.direction * (case.start + case.length/2)} 0 {case.height/2}",
                    size=f"{case.length/2} 2 {case.height/2}")
    elif case.kind == "T6":
        world.remove(ground)
        a, b = sorted((case.direction * case.start, case.direction * case.finish))
        intervals = ((x[0], a, .9, "ground"), (a, b, case.friction, "ground_low_mu"),
                     (b, x[-1], .9, "ground_exit"))
        for left, right, friction, name in intervals:
            geom = ground_geom(world, name, type="box", priority="1", friction=f"{friction} .004 .0002",
                               pos=f"{(left+right)/2} 0 -.10", size=f"{(right-left)/2} 2 .10")
            if name == "ground_low_mu":
                geom.set("rgba", ".47 .61 .74 1")
    ET.indent(frozen)
    frozen.write(path, encoding="utf-8", xml_declaration=True)
    return path


def actual_height(model, data, x, y=0.):
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    origin = np.array([x, y, 3.0])
    ray_geom = np.array([-1], dtype=np.int32)
    distance = mj.mj_ray(model, data, origin, np.array([0.,0.,-1.]), group, True, -1, ray_geom)
    if distance < 0:
        return np.nan
    return float(origin[2] - distance)


def freeze(cases, destination=OUT / "terrain_benchmark_manifest.json"):
    entries = []
    for case, layout in product(cases, ("planar", "3d")):
        path = build(case, layout)
        assets = {p.relative_to(ROOT).as_posix(): digest(p) for p in path.parent.glob("*.bin")}
        entries.append({"terrain": asdict(case), "layout": layout, "mjcf": path.relative_to(ROOT).as_posix(),
                        "sha256": digest(path), "assets": assets, "generator": "src.phase12_5a_terrain.geometry"})
    write_json(destination, {"frozen_planar": digest(BASE["planar"]), "frozen_spatial": digest(BASE["3d"]),
                             "protocol_sha256": digest(CONFIG), "terrain": entries})
    return entries
