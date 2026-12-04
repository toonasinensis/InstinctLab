STAIR_COURSES = {
    "stairs_up_down": (4, 3, 60),
    "stairs_up_down_9_12": (9, 12, 180),
}


def stair_course_layout(kind="stairs_up_down"):
    up_steps, down_steps, platform_cm = STAIR_COURSES[kind]
    width_cm = 120
    tread_cm = 30
    landing_cm = 150
    start_cm = 75
    sections = [(tread_cm, step * platform_cm / up_steps) for step in range(1, up_steps)]
    sections.append((landing_cm, platform_cm))
    sections.extend((tread_cm, step * platform_cm / down_steps) for step in range(down_steps - 1, 0, -1))
    boxes = []
    for index, (length_cm, height_cm) in enumerate(sections):
        boxes.append(
            dict(
                name=f"stair_course_{index}",
                center=[(start_cm + length_cm / 2) / 100, 0.0, height_cm / 200],
                dimensions=[length_cm / 100, width_cm / 100, height_cm / 100],
                rgba=[0.40, 0.49, 0.53, 1.0],
            )
        )
        start_cm += length_cm
    tile_size_m = max(12.0, 2 * (start_cm / 100 + 2.0))
    return dict(kind=kind, level=0, tile_size_m=tile_size_m, plane_height_m=0.0, boxes=boxes)
