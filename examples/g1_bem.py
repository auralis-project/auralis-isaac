"""Generate the native G1 filters and their mount manifest."""

import argparse

from auralis_isaac.device import bake

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", default="runs/g1/robot.usd")
    parser.add_argument("--output", default="runs/g1-bem.sofa")
    args = parser.parse_args()
    bake(args.output, g1=args.usd, dense=True)
