"""Read a delayed stereo pair and its four clocks from the bundled CPU scene."""

from opensentia import Scene


def main():
    with Scene.example().run(device="cpu") as env:
        port = env.port()
        env.advance(ms=200)
        rgb = port.read()["rgb"]
        sample = rgb.latest()
        print("Eyes", sample.eyes, "left shape", sample.eye("left_eye").shape)
        print("Start, end, processing done, arrival", rgb.timing[-1].tolist())
        print("Application read", sample.read_time)


if __name__ == "__main__":
    main()
