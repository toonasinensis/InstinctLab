import io
import math
import numpy as np
import xml.etree.ElementTree as ET
from itertools import pairwise
from pathlib import Path

BASE = Path(__file__).with_name("escalator_floors.xml")


RISE = 5.50
SLOPE = 0.5734
PITCH = 0.40
COMB_X = 12.40 / 2
EASING_HALF = 1.05 / 2
LOWER_KNEE = 0.66 + EASING_HALF - COMB_X
LANE_SPACING = 1.49
OVERALL_WIDTH = 3.25
UPPER_KNEE = LOWER_KNEE + RISE / SLOPE

LANDING_HEIGHT = 0.005
COVER_END = COMB_X + 1.30
ACCESS_START = COMB_X + 0.40
NEWEL_X = COMB_X + 0.35
RAMP_LENGTH = 1.2
TURN_X = COMB_X + 0.55
COUNT = math.ceil((4 * TURN_X + 2 * math.pi * 0.5) / PITCH)
CYCLE = COUNT * PITCH

TURN_RADIUS = (CYCLE - 4 * TURN_X) / (2 * math.pi)
TURN_LENGTH = math.pi * TURN_RADIUS
RUN_LENGTH = 2 * TURN_X
TREAD_HALF = 1.05 / 2
RAIL_OFFSET = TREAD_HALF + 0.06
CASING_DEPTH = 2 * TURN_RADIUS + 0.18
PIT_END = LOWER_KNEE + (CASING_DEPTH + 0.20) / SLOPE
UPPER_PIT_START = COMB_X - 0.55
OPENING_WEST = -COVER_END - 2.65
OPENING_HALF_WIDTH = 3.6
APPROACH_X = COVER_END + RAMP_LENGTH + 0.45
RIBS = np.arange(-10, 11) * 0.05

SPEED_X = 0.5 / math.hypot(1, SLOPE)

LANES = (("up", LANE_SPACING / 2, 1), ("down", -LANE_SPACING / 2, -1))


def numbers(values):
    return " ".join(f"{v:.6g}" for v in values)


def lane_bounds(y):
    return (-OVERALL_WIDTH / 2, 0) if y < 0 else (0, OVERALL_WIDTH / 2)


def resize_hall(world):
    outer, opening = OVERALL_WIDTH / 2, OPENING_HALF_WIDTH
    layouts = {
        "floor_1f_west": (-15, -COVER_END, -15, 15, 0),
        "floor_1f_east": (PIT_END, 15, -15, 15, 0),
        "pit_south": (-COVER_END, PIT_END, -15, -outer, 0),
        "pit_north": (-COVER_END, PIT_END, outer, 15, 0),
        "pit_divider": (-COVER_END, PIT_END, -0.035, 0.035, 0),
        "pit_base": (-COVER_END, PIT_END, -outer, outer, -CASING_DEPTH - 0.15),
        "east_2f": (COVER_END, 15, -15, 15, RISE),
        "upper_pit_south": (UPPER_PIT_START, COVER_END, -15, -outer, RISE),
        "upper_pit_north": (UPPER_PIT_START, COVER_END, outer, 15, RISE),
        "upper_pit_divider": (UPPER_PIT_START, COVER_END, -0.035, 0.035, RISE),
        "west_2f": (-15, OPENING_WEST, -15, 15, RISE),
        "north_2f": (OPENING_WEST, UPPER_PIT_START, opening, 15, RISE),
        "south_2f": (OPENING_WEST, UPPER_PIT_START, -15, -opening, RISE),
    }
    for geom in world.findall("geom"):
        name = geom.get("name")
        if name in layouts:
            x0, x1, y0, y1, top = layouts[name]
            geom.set("pos", numbers(((x0 + x1) / 2, (y0 + y1) / 2, top - 0.1)))
            geom.set("size", numbers(((x1 - x0) / 2, (y1 - y0) / 2, 0.1)))
        elif name and name.endswith("_wall"):
            pos = np.fromstring(geom.get("pos", ""), sep=" ")
            pos[2] = RISE + 0.75
            geom.set("pos", numbers(pos))
    for site in world.findall("site"):
        name = site.get("name", "")
        upper = name.endswith("2f")
        y = LANES[0 if name.startswith("up_") else 1][1]
        site.set("pos", numbers((APPROACH_X if upper else -APPROACH_X, y, RISE if upper else 0)))


def box(parent, pos, size, material, *, trim=False, **attrs):
    if trim:
        attrs["class"] = "trim"
    return ET.SubElement(parent, "geom", pos=numbers(pos), size=numbers(size), material=material, **attrs)


def beam(parent, start, end, width, depth, material, *, group="0"):
    dx, dz = end[0] - start[0], end[2] - start[2]
    mid = (np.array(start) + end) / 2
    box(
        parent,
        mid,
        (math.hypot(dx, dz) / 2, width / 2, depth / 2),
        material,
        euler=numbers((0, -math.degrees(math.atan2(dz, dx)), 0)),
        group=group,
    )


def signage(asset, world, files, name, title, pos, width):
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (256, 128), (30, 62, 60))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 62)
    except OSError:
        font = ImageFont.load_default()

    draw.text((128, 64), title, font=font, anchor="mm", fill=(248, 239, 214))
    data = io.BytesIO()
    canvas.save(data, format="PNG")
    file = f"{name}.png"
    files[file] = data.getvalue()
    ET.SubElement(asset, "texture", name=name, type="2d", file=file)
    ET.SubElement(asset, "material", name=name, texture=name, emission=".18")
    w, h = width / 2, width / 4

    verts = [(-w, 0, -h), (w, 0, -h), (w, 0, h), (-w, 0, h), (0, 0.04, 0)]
    ET.SubElement(
        asset,
        "mesh",
        name=name,
        vertex=numbers(np.ravel(verts)),
        texcoord="0 1 1 1 1 0 0 0 .5 .5",
        face="0 1 2 0 2 3 0 4 1 1 4 2 2 4 3 3 4 0",
    )
    ET.SubElement(
        world,
        "geom",
        type="mesh",
        mesh=name,
        material=name,
        pos=numbers(pos),
        attrib={"class": "trim"},
    )


def add_floor_details(asset, world, files):
    middle = (OPENING_WEST + UPPER_PIT_START) / 2
    half_length = (UPPER_PIT_START - OPENING_WEST) / 2
    portal_outer = OVERALL_WIDTH / 2
    end_y = (OPENING_HALF_WIDTH + portal_outer) / 2
    end_half = (OPENING_HALF_WIDTH - portal_outer) / 2
    for x, y, hx, hy, group in (
        (middle, OPENING_HALF_WIDTH + 0.04, half_length + 0.04, 0.04, "0"),
        (middle, -OPENING_HALF_WIDTH - 0.04, half_length + 0.04, 0.04, "3"),
        (OPENING_WEST - 0.04, 0, 0.04, OPENING_HALF_WIDTH, "3"),
        (UPPER_PIT_START + 0.04, end_y, 0.04, end_half, "0"),
        (UPPER_PIT_START + 0.04, -end_y, 0.04, end_half, "0"),
        (UPPER_PIT_START + 0.04, 0, 0.04, 0.18, "0"),
    ):
        box(world, (x, y, RISE + 0.52), (hx, hy, 0.52), "glass", group=group)
        box(world, (x, y, RISE + 1.055), (hx, hy, 0.035), "metal", group=group)
    for x in (OPENING_WEST - 1.5, COVER_END + 1.65):
        for y in (-6, 6):
            box(
                world,
                (x, y, (RISE - 0.2) / 2),
                (0.19, 0.19, (RISE - 0.2) / 2),
                "concrete",
                group="3" if x < OPENING_WEST or y < 0 else "0",
            )

    for x, z in ((-APPROACH_X - 0.35, 0), (APPROACH_X + 0.35, RISE)):
        for _, y, direction in LANES:
            box(world, (x, y, z + 0.002), (0.68, 0.045, 0.001), "teal", trim=True)
            for side in (-1, 1):
                box(
                    world,
                    (x + 0.55 * direction, y + 0.13 * side, z + 0.003),
                    (0.22, 0.04, 0.001),
                    "teal",
                    trim=True,
                    euler=numbers((0, 0, -side * direction * 40)),
                )
    for label, x, y, z in (
        ("B1", -COVER_END - 0.55, 2.65, 0),
        ("1F", COVER_END - 0.25, 2.65, RISE),
    ):
        box(world, (x, y, z + 0.52), (0.47, 0.07, 0.52), "metal")
        signage(asset, world, files, label, label, (x, y - 0.075, z + 0.76), 0.94)


def approach_ramp(asset, world, lane, y, side, floor):
    name = f"{lane}_ramp_{side}"
    vertices = [
        (side * x, edge, floor + z)
        for edge in lane_bounds(y)
        for x, z in (
            (COVER_END + RAMP_LENGTH, 0),
            (COVER_END, 0),
            (COVER_END, LANDING_HEIGHT),
        )
    ]
    ET.SubElement(asset, "mesh", name=name, vertex=numbers(np.ravel(vertices)))
    ET.SubElement(world, "geom", name=name, type="mesh", mesh=name, material="deck")


def add_landing(asset, world, lane, y, side, floor):
    approach_ramp(asset, world, lane, y, side, floor)
    top = floor + LANDING_HEIGHT
    y0, y1 = lane_bounds(y)
    deck_y, deck_half = (y0 + y1) / 2, (y1 - y0) / 2

    def plate(a, b, depth, material, name):
        box(
            world,
            (side * (a + b) / 2, deck_y, top - depth / 2),
            ((b - a) / 2, deck_half, depth / 2),
            material,
            name=f"{lane}_{name}_{side}",
        )

    plate(COMB_X, ACCESS_START, 0.003, "comb_metal", "comb")
    plate(ACCESS_START, COVER_END, 0.032, "deck", "access_cover")
    for offset in RIBS[:-1] + 0.025:
        box(
            world,
            (side * (COMB_X - 0.034), y + offset, top - 0.002),
            (0.036, 0.009, 0.002),
            "amber",
            trim=True,
        )
    for x in (ACCESS_START + 0.02, ACCESS_START + 0.47, COVER_END - 0.04):
        box(
            world,
            (side * x, deck_y, top + 0.0005),
            (0.004, deck_half - 0.05, 0.0005),
            "rubber",
            trim=True,
        )
    for edge in (y0 + 0.025, y1 - 0.025):
        box(
            world,
            (
                side * (COMB_X + COVER_END) / 2,
                edge,
                floor + (LANDING_HEIGHT - CASING_DEPTH) / 2,
            ),
            ((COVER_END - COMB_X) / 2, 0.025, (LANDING_HEIGHT + CASING_DEPTH) / 2),
            "metal",
            group="1",
        )

    radius = 0.40
    angles = np.linspace(0, np.pi, 13)
    rim = [(side * (NEWEL_X + radius * np.sin(t)), top + 0.94 - radius * (1 - np.cos(t))) for t in angles]
    name = f"{lane}_newel_{side}"
    vertices = [(x, dy, z) for dy in (-0.032, 0.032) for x, z in rim]
    ET.SubElement(asset, "mesh", name=name, vertex=numbers(np.ravel(vertices)))
    for edge in (y - RAIL_OFFSET, y + RAIL_OFFSET):
        ET.SubElement(
            world,
            "geom",
            type="mesh",
            mesh=name,
            pos=numbers((0, edge, 0)),
            material="glass",
            group="1",
        )
        for (x1, z1), (x2, z2) in pairwise(rim):
            ET.SubElement(
                world,
                "geom",
                type="capsule",
                fromto=numbers((x1, edge, z1, x2, edge, z2)),
                size=".046",
                material="rubber",
                group="1",
            )

    for a, b in ((y0, y - TREAD_HALF), (y + TREAD_HALF, y1)):
        box(
            world,
            (side * (UPPER_PIT_START + COMB_X) / 2, (a + b) / 2, top - 0.025),
            ((COMB_X - UPPER_PIT_START) / 2, (b - a) / 2, 0.025),
            "deck",
        )


def track_profile(x):
    def eased_positive(u):
        width = EASING_HALF
        blend = np.clip((u + width) / (2 * width), 0, 1)
        return width * blend**2 + np.maximum(u - width, 0), blend

    low, dlow = eased_positive(x - LOWER_KNEE)
    high, dhigh = eased_positive(x - UPPER_KNEE)

    u = np.clip((np.abs(x) - COMB_X - 0.05) / 0.26, 0, 1)
    dip = 0.08 * u * u * (3 - 2 * u)
    height = LANDING_HEIGHT - 0.005 + SLOPE * (low - high) - dip
    gradient = SLOPE * (dlow - dhigh) - 0.08 * 6 * u * (1 - u) * np.sign(x) / 0.26
    return height, gradient


def track_pose(distance):
    phase = np.remainder(distance, CYCLE)
    upper_turn = (phase >= RUN_LENGTH) & (phase < RUN_LENGTH + TURN_LENGTH)
    returning = (phase >= RUN_LENGTH + TURN_LENGTH) & (phase < 2 * RUN_LENGTH + TURN_LENGTH)
    lower_turn = phase >= 2 * RUN_LENGTH + TURN_LENGTH
    x = np.where(returning, TURN_X - (phase - RUN_LENGTH - TURN_LENGTH), phase - TURN_X)
    x = np.clip(x, -TURN_X, TURN_X)
    z, gradient = track_profile(x)
    dx = np.where(returning, -1.0, 1.0)
    dz = gradient * dx
    z -= np.where(returning, 2 * TURN_RADIUS, 0)
    angle = np.where(returning, np.pi, 0.0)
    for mask, start, side in (
        (upper_turn, RUN_LENGTH, 1),
        (lower_turn, 2 * RUN_LENGTH + TURN_LENGTH, -1),
    ):
        theta = (phase[mask] - start) / TURN_RADIUS
        sn, cs = np.sin(theta), np.cos(theta)
        x[mask] = side * (TURN_X + TURN_RADIUS * sn)
        end_height = LANDING_HEIGHT - 0.005 - 0.08 + (RISE if side == 1 else 0)
        z[mask] = end_height - TURN_RADIUS + side * TURN_RADIUS * cs
        dx[mask], dz[mask] = side * cs, -side * sn
        angle[mask] = theta + (0 if side == 1 else np.pi)
    angle += 2 * np.pi * np.floor(distance / CYCLE)
    return (x, z, angle), (dx, dz, (upper_turn | lower_turn) / TURN_RADIUS)


def build_hall():
    root = ET.parse(BASE).getroot()
    world, asset = root.find("worldbody"), root.find("asset")
    assert world is not None and asset is not None
    resize_hall(world)
    files = {}
    add_floor_details(asset, world, files)
    for lane, y, _ in LANES:
        y0, y1 = lane_bounds(y)

        for x0, z0, x1, z1 in (
            (-COVER_END, 0, LOWER_KNEE, 0),
            (LOWER_KNEE, 0, UPPER_KNEE, RISE),
            (UPPER_KNEE, RISE, COVER_END, RISE),
        ):
            for edge in (y0 + 0.035, y1 - 0.035):
                beam(
                    world,
                    (x0, edge, z0 + (0.21 - CASING_DEPTH) / 2),
                    (x1, edge, z1 + (0.21 - CASING_DEPTH) / 2),
                    0.07,
                    CASING_DEPTH + 0.21,
                    "metal",
                    group="1",
                )
            beam(
                world,
                (x0, (y0 + y1) / 2, z0 - CASING_DEPTH - 0.03),
                (x1, (y0 + y1) / 2, z1 - CASING_DEPTH - 0.03),
                y1 - y0,
                0.06,
                "metal",
            )
        for x0, z0, x1, z1 in (
            (-NEWEL_X, 0, LOWER_KNEE, 0),
            (LOWER_KNEE, 0, UPPER_KNEE, RISE),
            (UPPER_KNEE, RISE, NEWEL_X, RISE),
        ):
            for side in (-1, 1):
                edge = y + side * RAIL_OFFSET
                for height, width, depth, mat in (
                    (0.48, 0.065, 0.88, "glass"),
                    (0.94, 0.092, 0.095, "rubber"),
                    (0.07, 0.125, 0.29, "metal"),
                ):
                    beam(
                        world,
                        (x0, edge, z0 + LANDING_HEIGHT + height),
                        (x1, edge, z1 + LANDING_HEIGHT + height),
                        width,
                        depth,
                        mat,
                        group="1",
                    )

            for a, b in ((y0, y - TREAD_HALF), (y + TREAD_HALF, y1)):
                beam(
                    world,
                    (x0, (a + b) / 2, z0 + 0.08),
                    (x1, (a + b) / 2, z1 + 0.08),
                    b - a,
                    0.12,
                    "deck",
                    group="1",
                )
        for side, floor in ((-1, 0), (1, RISE)):
            add_landing(asset, world, lane, y, side, floor)
        for i in range(COUNT):
            body = ET.SubElement(world, "body", name=f"{lane}_{i}", pos=numbers((0, y, 0)), gravcomp="1")
            for axis, vec in (("x", "1 0 0"), ("z", "0 0 1")):
                ET.SubElement(body, "joint", name=f"{lane}_{i}_{axis}", type="slide", axis=vec)
            ET.SubElement(body, "joint", name=f"{lane}_{i}_pitch", type="hinge", axis="0 1 0")
            finish = "light_tread" if i % 6 == 0 else "step_metal"
            box(
                body,
                (0, 0, -0.018),
                (PITCH / 2 - 0.001, TREAD_HALF, 0.018),
                finish,
                name=f"{lane}_{i}_tread",
                mass="68",
            )

            box(body, (-0.185, 0, -0.138), (0.014, TREAD_HALF, 0.102), "riser", mass="22")
            for off in RIBS:
                box(body, (0, off, 0.001), (0.196, 0.009, 0.001), "metal", trim=True, mass="0")
            box(
                body,
                (-0.179, 0, 0.003),
                (0.011, TREAD_HALF - 0.01, 0.001),
                "amber",
                trim=True,
                mass="0",
            )
    return root, files
