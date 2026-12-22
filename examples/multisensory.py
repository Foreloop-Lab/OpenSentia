"""Two observers share a physical clock and diverge only after a common prefix."""

import numpy as np

from opensentia import Devices, Drive, Joint, Observer, Scene, Trajectory, World


def make(sign):
    path = Trajectory((0, 800, 1600), ((0, 0, 1.1), (0, 0, 1.1), (0, 0, 1.1 + sign * 0.002)))
    o = Observer.stereo(
        trajectory=path,
        resolution=(96, 64),
        delay="80ticks",
        eye_joint=Joint.rotation(("yaw",), drive=Drive(delay="120ticks")),
    )
    o.add_imu("imu", parent="head").add_joint_sensor("feedback", "left_eye")
    return o.add_echo("copy", "left_eye")


world = World(gravity=(0, 0, 0)).add_sphere("ball", position=(0, 1, 1.1))
with Scene(world, observers={"up": make(1), "down": make(-1)}).run(
    output="numpy", devices=Devices(physics="cpu")
) as env:
    ports = [env.port(k) for k in ("up", "down")]
    for port in ports:
        port.act(left_eye={"yaw": 0.15})
    env.advance(frames=1)
    a, b = [p.read() for p in ports]
    for k in a:
        np.testing.assert_array_equal(a[k].values, b[k].values)
        print(k, a[k].timing[-1].tolist())
    env.advance(steps=5)
    a, b = [p.read() for p in ports]
    np.testing.assert_array_equal(a["rgb"].values, b["rgb"].values)
    assert a["imu"].values[0, 2] > b["imu"].values[0, 2]
    print("First distinct acceleration at", int(a["imu"].timing[0, 1]))
