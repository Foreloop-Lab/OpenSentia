"""Independently reset one observer's world and preserve the other row's local clock."""

from opensentia import Observer, Scene, World

world = World(backend="mujoco", gravity=(0, 0, 0)).add_sphere(
    "ball", position=(0, 1, 1.1), velocity_m_s=(0.15, 0, 0)
)
rigs = [Observer.stereo(position_m=(x, 0, 1.1), resolution=(96, 64)) for x in (-0.03, 0.03)]

with Scene(world).batch(2, output="device", rigs=rigs) as env:
    for row in env.advance(frames=2).drain():
        print(row["stream"], row["worlds"], row["values"].shape)
    before = env.generations
    env.reset(worlds=[0])
    assert env.world_ticks == (0, 1600)
    assert env.generations == (before[0] + 1, before[1])
    for row in env.advance(frames=1).drain():
        print(
            "Local exposure ends", row["timing"][:, 1].tolist(), "generations", row["generations"]
        )
    assert env.world_ticks == (800, 2400)
