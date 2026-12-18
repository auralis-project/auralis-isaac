"""Bake the two-channel spherical reference array from the repository root."""

from auralis_isaac import AcousticRobot


def sphere():
    robot = AcousticRobot.from_urdf("examples/sphere.urdf")
    robot.add_microphone("head", [0, 0.13, 0])
    robot.add_microphone("head", [0, -0.13, 0])
    robot.set_material("rigid", 0.001, 0)
    return robot


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--transition", type=int, default=1700)
    print(
        sphere().bake(
            directions=128, holdout=48, workers=5, transition=parser.parse_args().transition
        )
    )
