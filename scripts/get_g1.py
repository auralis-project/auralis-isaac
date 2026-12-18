"""Fetch the Isaac Lab minimal G1 USD through the installed asset resolver."""

from pathlib import Path
from shutil import copyfile

from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

if __name__ == "__main__":
    path = retrieve_file_path(f"{ISAACLAB_NUCLEUS_DIR}/Robots/Unitree/G1/g1_minimal.usd")
    target = Path("runs/g1/robot.usd")
    target.parent.mkdir(parents=True, exist_ok=True)
    copyfile(path, target)
