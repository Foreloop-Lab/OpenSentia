"""Produce the README plate from an actual local capture and an isolated host camera."""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from opensentia import (
    Body,
    Joint,
    Observer,
    Recording,
    Scene,
    World,
    inspect_views,
    rgb_frame,
    scene_schema,
)

INK, SECONDARY, PAPER = "#30373B", "#516069", "#FCFBF7"
BLUE, VERMILION = "#245998", "#B64329"


def capture(directory):
    scene = scene_schema()["example"]
    world = World(**dict(scene["world"], floor_z_m=0.81, grid_m=0.12))
    for name, body in scene["objects"].items():
        world.add(name, Body(**body))
    eyes = Observer.parse(dict(scene["observer"], joint=Joint.rotation(("yaw",))))
    side = Observer.mono(
        position_m=(-0.95, 0.45, 1.49),
        yaw_pitch_roll_rad=(-math.radians(60), -0.33, 0),
        resolution=(512, 288),
        vfov_deg=40,
    )
    path = directory / "signals.osr"
    with Scene(world, eyes, render=scene["render"]).run(device="cpu", inspection_capacity=3) as env:
        with env.record(path):
            port = env.port()
            command = 0.28
            port.act(head=[command])
            for _ in range(12):
                env.advance(frames=1)
                frames = port.read()
            frame = rgb_frame(frames["rgb"])
            host = inspect_views(env, [side], render=scene["render"], exposure_tick=frame)[0]
            assert host["source"] == "host_view" and host["tick"] == frame.timing[1]
    recorded = Recording(path).rgb_at(frame.timing[1])
    np.testing.assert_array_equal(frame.numpy(), recorded.numpy())
    assert recorded.read_tick == frame.read_tick
    return command, recorded, host["view"].rgb[0]


def plate(directory):
    command, frame, side = capture(directory)
    end, arrive, read = frame.timing[1], frame.timing[3], frame.read_tick
    print("Command at 0", command, "rad/s, exposure", frame.timing, "read", read)
    img = Image.new("RGB", (1680, 628), PAPER)
    draw = ImageDraw.Draw(img)

    def text(x, y, label, size=28, colour=INK, title=False, anchor="ls"):
        family = ["georgia.ttf", "DejaVuSerif.ttf"] if title else ["segoeui.ttf", "DejaVuSans.ttf"]
        for name in family:
            try:
                font = ImageFont.truetype(name, size)
                break
            except OSError:
                font = ImageFont.load_default(size=size)
        draw.text((x, y), label, font=font, fill=colour, anchor=anchor)

    text(48, 66, "What reaches the observer?", 48, title=True)
    text(
        1632, 64, f"Head yaw command   +{command:.2f} rad/s   at tick 0", 27, SECONDARY, anchor="rs"
    )
    for i, (label, pixels) in enumerate(
        zip(
            ("Host view  /  privileged", "Left eye  /  delivered", "Right eye  /  delivered"),
            (side, *frame.numpy()),
            strict=True,
        )
    ):
        x = 48 + i * 536
        text(x, 131, label, 29, VERMILION if i == 0 else BLUE)
        image = Image.fromarray(pixels)
        img.paste(image.resize((512, 288), Image.Resampling.NEAREST), (x, 155))
    text(48, 518, "Delivery clock", 34, title=True)
    text(48, 566, "48,000 ticks / s", 26, SECONDARY)
    start, stop = 508, 1520

    def position(tick):
        return round(start + (tick - end) / (read - end) * (stop - start))

    draw.line((start, 542, stop, 542), fill="#909B9F", width=3)
    draw.line((start, 542, position(arrive), 542), fill=BLUE, width=5)
    for tick, label, colour in (
        (end, "Exposure", INK),
        (arrive, "Arrival", BLUE),
        (read, "Read", INK),
    ):
        x = position(tick)
        draw.ellipse((x - 9, 533, x + 9, 551), fill=colour)
        text(x, 512, label, 26, colour, anchor="ms")
        text(x, 592, f"{tick:,}", 29, colour, anchor="ms")
    img.save(directory / "observation.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    plate(args.out)
