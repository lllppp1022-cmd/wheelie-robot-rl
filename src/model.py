"""Generate the delivered MJCF models from one mechanical configuration."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WHEELS = ("fl", "fr", "rl", "rr")


def load_config(path):
    # JSON is a subset of YAML 1.2 and keeps this runtime dependency-free.
    return json.loads(Path(path).read_text(encoding="utf-8"))


def vec(values):
    return " ".join(f"{v:.10g}" for v in values)


def add(node, tag, **attrs):
    return ET.SubElement(node, tag, {k: str(v) for k, v in attrs.items()})


def box_inertia(mass, size):
    x, y, z = size
    return np.array([y*y+z*z, x*x+z*z, x*x+y*y]) * mass / 12


def model_xml(p, a, variant="planar", fixture=False):
    if variant not in ("planar", "3d") or fixture and variant != "planar":
        raise ValueError("Unsupported model or fixture combination")
    root = ET.Element("mujoco", model=f'{p["version"]}_{variant}' + ("_fixture" if fixture else ""))
    add(root, "compiler", angle="radian", inertiafromgeom="false")
    option = add(root, "option", timestep=p["dt"], gravity=vec((0, 0, -p["gravity"])),
                 integrator="implicitfast", solver="Newton", cone="elliptic", iterations="80", tolerance="1e-10")
    add(option, "flag", energy="enable")
    add(root, "statistic", extent="2", center="0 0 0.35")
    visual = add(root, "visual")
    add(visual, "global", offwidth="1280", offheight="720")
    add(visual, "quality", shadowsize="2048", offsamples="4")
    defaults = add(root, "default")
    add(defaults, "geom", friction=vec(p["friction"]), solref=vec(p["solref"]),
        solimp=vec(p["solimp"]), condim="6", contype="2", conaffinity="1")
    asset = add(root, "asset")
    add(asset, "texture", name="sky", type="skybox", builtin="gradient", width="256", height="768",
        rgb1=".75 .81 .87", rgb2=".88 .91 .94")
    add(asset, "texture", name="grid", type="2d", builtin="checker", width="512", height="512",
        rgb1=".73 .77 .81", rgb2=".84 .87 .90", mark="edge", markrgb=".62 .67 .72")
    add(asset, "material", name="floor", texture="grid", texrepeat="0.5 0.5", texuniform="true", reflectance="0")
    world = add(root, "worldbody")
    add(world, "light", pos="0 -2 4", dir="0 .35 -1", diffuse=".85 .85 .85", directional="true")
    add(world, "light", pos="1 2 3", dir="-.3 -.5 -1", diffuse=".45 .48 .55", castshadow="false")
    add(world, "geom", name="ground", type="plane", size="0 0 .1", material="floor", contype="1", conaffinity="2")
    for name, endpoint, color in (("x", ".36 0 .004", ".8 .14 .17 1"),
                                  ("y", "0 .36 .004", ".14 .53 .25 1"),
                                  ("z", "0 0 .36", ".15 .35 .85 1")):
        add(world, "geom", name=f"world_{name}", type="capsule", size=".006", contype="0",
            conaffinity="0", fromto=f"0 0 .004 {endpoint}", rgba=color, group="2")
    base = add(world, "body", name="chassis", pos=vec((0, 0, .35 if fixture else p["radius"])))
    if not fixture:
        if variant == "3d":
            add(base, "freejoint", name="base")
        else:
            for name, axis, kind in (("x", "1 0 0", "slide"), ("z", "0 0 1", "slide"),
                                     ("pitch", "0 1 0", "hinge")):
                add(base, "joint", name=name, type=kind, axis=axis)
    add(base, "inertial", pos=vec(p["chassis_com"]), mass=p["chassis_mass"],
        diaginertia=vec(p["chassis_inertia"]))

    def geometry(body, name, color, **shape):
        add(body, "geom", name=name, group="3", rgba=".86 .22 .19 0", **shape)
        add(body, "geom", name=f"{name}_visual", group="2", contype="0", conaffinity="0", rgba=color, **shape)

    geometry(base, "body_hull", ".11 .25 .39 1", type="box", pos=vec(p["chassis_box_center"]),
             size=vec(np.asarray(p["chassis_size"]) / 2))
    ballast = add(base, "body", name="ballast", pos=vec(p["ballast"]))
    add(ballast, "inertial", pos="0 0 0", mass=p["ballast_mass"],
        diaginertia=vec(box_inertia(p["ballast_mass"], p["ballast_size"])))
    geometry(ballast, "ballast_hull", ".25 .42 .55 1", type="box", size=vec(np.asarray(p["ballast_size"]) / 2))
    total = p["chassis_mass"] + p["ballast_mass"] + 4 * p["wheel_mass"]
    com = (p["chassis_mass"] * np.asarray(p["chassis_com"]) + p["ballast_mass"] * np.asarray(p["ballast"])) / total
    add(base, "site", name="com", type="sphere", size=".026", pos=vec(com), rgba="1 .42 .06 1", group="2")
    for name, pos, axes in (
        ("side", "0 -1.9 .35", "1 0 0 0 .12 1"),
        ("oblique", "1.2 -1.65 .95", ".81 .59 0 -.22 .30 .93"),
        ("front", "1.8 0 .49", "0 1 0 -.21 0 1"),
        ("top", "0 0 2.0", "1 0 0 0 1 0"),
        ("tracking", ".95 -1.8 .78", ".885 .467 0 -.15 .285 .947"),
    ):
        add(base, "camera", name=name, pos=pos, xyaxes=axes, mode="track", fovy="34")
    add(world, "camera", name="fixed_side", pos="0 -2.6 .46", xyaxes="1 0 0 0 .10 1", fovy="38")
    motors = add(root, "actuator")
    for i, name in enumerate(WHEELS):
        x = p["wheelbase"] / 2 * (1 if i < 2 else -1)
        y = p["track"] / 2 * (1 if i % 2 == 0 else -1)
        wheel = add(base, "body", name=f"wheel_{name}", pos=vec((x, y, 0)))
        m, r, width = p["wheel_mass"], p["radius"], p["wheel_width"]
        transverse = m * (3*r*r + width*width) / 12
        add(wheel, "inertial", pos="0 0 0", mass=m, diaginertia=vec((transverse, m*r*r/2, transverse)))
        add(wheel, "joint", name=name, type="hinge", axis="0 1 0", damping=a["wheel_damping"])
        geometry(wheel, f"tire_{name}", ".10 .12 .15 1", type="cylinder", size=vec((r, width/2)),
                 euler="1.57079632679 0 0")
        hub_y = np.sign(y) * (width/2 + 0.002)
        color = ".23 .59 .78 1" if i < 2 else ".55 .59 .63 1"
        add(wheel, "geom", name=f"hub_{name}", type="cylinder", size=".059 .003",
            pos=vec((0, hub_y, 0)), euler="1.57079632679 0 0", rgba=color,
            contype="0", conaffinity="0", group="2")
        add(wheel, "geom", name=f"index_{name}", type="box", size=".025 .002 .005",
            pos=vec((.027, hub_y + np.sign(y)*.004, 0)), rgba=".91 .94 .96 1", contype="0",
            conaffinity="0", group="2")
        limit = a["torque_max"]
        add(motors, "motor", name=f"motor_{name}", joint=name, gear="1", ctrllimited="true",
            ctrlrange=vec((-limit, limit)), forcelimited="true", forcerange=vec((-limit, limit)))
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


def write_models(p, a, destination=ROOT / "assets/mjcf"):
    destination.mkdir(parents=True, exist_ok=True)
    for variant in ("planar", "3d"):
        (destination / f"wheelie_robot_{variant}.xml").write_text(model_xml(p, a, variant), encoding="utf-8")
    (destination / "wheelie_robot_air_fixture.xml").write_text(model_xml(p, a, fixture=True), encoding="utf-8")
