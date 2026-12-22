"""Compare two explicit angular sampling methods in one world."""

from opensentia import (
    Devices,
    Observer,
    ReceptorArray,
    Scene,
    World,
    inspect_receptors,
)

scene = World(floor_z_m=None, gravity=(0, 0, 0))
scene.add_sphere("target", position=(0, 1, 1.1), velocity_m_s=(0.3, 0, 0), color=(235, 60, 20))
observer = Observer().add_frame("head", position_m=(0, 0, 1.1))
for method in ("direct", "environment"):
    layout = ReceptorArray.dome(1024, 120, samples=4, acceptance_deg=5, method=method)
    observer.add_receptors(method, layout, parent="head")
with Scene(scene, observer).run(output="numpy", devices=Devices(physics="cpu")) as env:
    for name, stream in env.advance(frames=1).read().items():
        light = stream.values[-1]
        print(name, light.shape, "red responses", int((light[:, 0] > 0.25).sum()))
    print("Host geometric ray hits", int((inspect_receptors(env, "direct")["owner"] > 0).sum()))
