# Auralis Isaac

Microphone arrays for Isaac Sim and Isaac Lab, powered by [Auralis](https://github.com/auralis-project/auralis).

In a Python environment with Auralis and Isaac Lab installed, run

```sh
python -m pip install -e .
python -m examples.sphere
```

[The example](examples/sphere.py) builds a two-channel array from a URDF.
For a USD robot, use `AcousticRobot.from_usd(path)`. Attach a baked array
with `robot.attach(env, field)` and call `observe(positions, samples)`
with room-local positions in metres and dry audio blocks.

For tests outside Isaac Sim, install `.[test]` and run `python -m pytest`.
