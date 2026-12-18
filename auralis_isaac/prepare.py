"""Generate or convert static scenes and emit a replayable JSONL manifest."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np

from .datasets import houses, procthor, replica
from .scenes import apartment
from .usd import load_usd


def variants(args):
    if args.kind == "generate":
        for idx in range(args.start, args.start + args.count):
            yield idx, apartment(args.seed + idx, args.area, args.doors)
    elif args.kind == "procthor":
        stream = islice(houses(args.input), args.start, args.start + args.count)
        for idx, doc in enumerate(stream, args.start):
            yield idx, procthor(doc)
    else:
        suffix = "*.scene_instance.json" if args.kind == "replica" else "*.usd*"
        paths = sorted(args.input.glob(suffix)) if args.input.is_dir() else [args.input]
        mapping = json.loads(args.materials.read_text()) if args.materials else None
        for idx, path in enumerate(paths[args.start : args.start + args.count], args.start):
            if args.kind == "replica":
                scene = replica(path, args.root, args.limit)
            else:
                scene = load_usd(path, args.limit, mapping)
            yield idx, scene


def prepare(args):
    if args.count < 1 or args.start < 0 or args.limit < 0:
        raise ValueError("Check count, start and triangle limit")
    if args.kind != "generate" and args.input is None:
        raise ValueError("Please specify --input")
    if args.randomize and args.kind == "generate":
        raise ValueError("Generated scenes already randomize materials")
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.kind}-{args.start:06d}"
    total = 0
    with (args.out / (name + ".jsonl")).open("x") as manifest:
        for index, scene in variants(args):
            if args.randomize:
                rng = np.random.default_rng(args.seed + index)
                presets = {
                    "plaster": ["brick", "plaster", "drywall"],
                    "parquet": ["parquet", "wood_floor", "carpet_thin"],
                    "wood_panel": ["wood_panel", "door_wood"],
                    "carpet_heavy": ["carpet_heavy", "carpet_thin"],
                }
                mapping = {k: str(rng.choice(values)) for k, values in presets.items()}
                for part in scene.parts:
                    part.material = mapping.get(part.material, part.material)
                scene.metadata["material_seed"] = args.seed + index
            file = args.out / f"{args.kind}-{index:06d}.usdc"
            if file.exists() or file.with_suffix(".json").exists():
                raise FileExistsError(file)
            if args.layout:
                layout = json.loads(args.layout.read_text())
                for key in ["size", "sources", "receivers"]:
                    scene.metadata[key] = layout[key]
            if args.check:
                room = scene.room()
                if args.kind == "generate" and not room.is_closed:
                    raise ValueError(f"Open generated room {index}")
                record = {
                    "triangles": len(room.faces),
                    "closed": room.is_closed,
                    "volume": room.volume,
                }
            else:
                record = {}
            scene.save(file)
            record.update(
                index=index, usd=file.name, parts=len(scene.parts), metadata=scene.metadata
            )
            manifest.write(json.dumps(record) + "\n")
            total += 1
    if not total:
        raise ValueError("No matching scenes in requested range")
    print(f"Wrote {total} scenes to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["generate", "usd", "replica", "procthor"])
    p.add_argument("out", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--root", type=Path, help="ReplicaCAD dataset root")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--area", type=float)
    p.add_argument("--doors", choices=["open", "closed", "random"], default="open")
    p.add_argument(
        "--limit",
        type=int,
        default=750,
        help="Triangles per imported mesh/material, zero disables reduction",
    )
    p.add_argument("--materials", type=Path, help="USD label substring to Auralis preset JSON")
    p.add_argument("--layout", type=Path, help="JSON with size, sources and receivers in metres")
    p.add_argument("--randomize", action="store_true")
    p.add_argument(
        "--check", action="store_true", help="Construct Auralis rooms and report topology"
    )
    prepare(p.parse_args())
