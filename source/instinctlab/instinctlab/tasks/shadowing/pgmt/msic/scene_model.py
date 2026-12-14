import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco


def build_scene_model(info, dt, mjcf, add_geometry=None):
    root = ET.parse(mjcf).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((Path(mjcf).parent / compiler.get("meshdir")).resolve()))
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", str(dt))
    option.set("integrator", "implicitfast")
    for contact in root.findall("contact"):
        for pair in list(contact):
            if pair.tag == "pair" and pair.get("geom2") == "floor":
                contact.remove(pair)
    for default in root.iter("default"):
        if default.get("class") == "collision":
            default.find("geom").set("friction", "1.0 0.005 0.0001")
    floor = next(g for g in root.iter("geom") if g.get("name") == "floor")
    for key, value in dict(
        group="0", contype="1", friction="1.0 0.005 0.0001", pos=f"0 0 {info['plane_height_m']}"
    ).items():
        floor.set(key, value)
    world = root.findall("worldbody")[-1]
    for box in info["boxes"]:
        ET.SubElement(
            world,
            "geom",
            name=box["name"],
            type="box",
            group="0",
            contype="1",
            conaffinity="1",
            pos=" ".join(map(str, box["center"])),
            size=" ".join(str(s / 2) for s in box["dimensions"]),
            rgba=" ".join(map(str, box["rgba"])),
            friction="1.0 0.005 0.0001",
        )
    assets = add_geometry(root, world) if add_geometry is not None else None
    if "file_surface" in info:
        info["file_surface"].add_heightfield(root, world)
    xml = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    model.dof_frictionloss[:] = 0
    model.dof_damping[:] = 0
    return model, xml, info
