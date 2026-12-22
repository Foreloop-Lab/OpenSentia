"""Compare isolated eye rotation, head motion and counter-rotation."""

import numpy as np

from opensentia import Devices, Joint, Observer, Scene, World, inspect_observer

scene = World(gravity=(0, 0, 0)).add_sphere("target", position=(0, 1, 1.1))
observer = Observer.head_eyes(resolution=(160, 120), joint=Joint.rotation(("yaw",)))
observer.add_imu("vestibular", parent="head").add_joint_sensor("angle", "left_eye")
with Scene(scene, observer).run(output="numpy", devices=Devices(physics="cpu")) as base:
    first = base.read()["rgb"].values[-1]
    actions = {
        "left_only": {"left_eye": [0.6, 0]},
        "head_only": {"head": [0.6]},
        "vergence": {"left_eye": [-0.3, 0], "right_eye": [0.3, 0]},
        "counter_rotation": {"head": [0.6], "left_eye": [-0.6, 0], "right_eye": [-0.6, 0]},
    }
    for label, command in actions.items():
        with base.fork() as env:
            port = env.port()
            port.act(**command)
            env.advance(frames=6)
            samples = port.read()
            changes = np.any(first != samples["rgb"].values[-1], axis=-1).sum(axis=(1, 2))
            print(label, changes.tolist(), samples["vestibular"].values[-1].tolist())
            if label == "left_only":
                assert changes[0] > 0 and changes[1] == 0
            if label == "vergence":
                print(
                    "Axis intersection in meters",
                    inspect_observer(env)["pairs"]["rgb"]["intersection_m"],
                )
