"""Bake two microphones on a spherical head."""

from pathlib import Path

from auralis_isaac import AcousticRobot


def sphere():
    robot = AcousticRobot.from_urdf(Path(__file__).with_suffix(".urdf"))
    robot.add_microphone("head", [0, 0.13, 0])
    robot.add_microphone("head", [0, -0.13, 0])
    return robot


if __name__ == "__main__":
    print(sphere().bake(engine="native"))
