# Rigid microphone arrays

Install the bake and scene extras in the Auralis CUDA environment described
in [the G1 example](g1.md). Run from the repository root. The following
example loads [a two-microphone head](../examples/sphere.urdf).

```python
from auralis_isaac import AcousticRobot

robot = AcousticRobot.from_urdf("examples/sphere.urdf")
robot.add_microphone("head", [0, 0.13, 0])
robot.add_microphone("head", [0, -0.13, 0])
device = robot.bake(directions=128, holdout=48, workers=5)
print(device)
```

For USD use `AcousticRobot.from_usd("runs/g1/robot.usd")`. Inspect
`robot.frames.keys()` for link names. Check the points in link coordinates
before baking. Each microphone must lie in air with enough clearance for
the finite difference grid. The probe sphere must enclose the selected
geometry and the array. Increase `radius` for larger devices.

- USD imports visible meshes and supported primitives with stage units,
  transforms and bound material names. A rigid body ancestor defines the
  link, with the parent prim as fallback. The default face limit is 600
  per material region. Use `limit=0` to keep all triangles.
- URDF imports boxes, cylinders, spheres and external meshes, using collision
  geometry when a link lacks visuals. Pass `packages={"name": "/path/to/pkg"}`
  for package URIs. Joint origins define the zero pose.
- Positions are in metres along the local link axes. The array origin is
  their centroid. Channels follow insertion order. Use one array per
  independently moving link. Optional `links=["head", "torso"]` in
  `bake` includes other surfaces frozen at the reference pose. By default
  only the microphone link contributes. Inspect overlaps and watertightness
  before using imported meshes for quantitative work.
- Closed rigid meshes use native Auralis BEM by default. Keep the SOFA file
  with its `.mount.json` manifest and any reserved `.probes.npz` responses.
  Use `engine="native"` for a CPU solve or the default `engine="gpu"` for CUDA.
- Calling `set_material` selects the material-aware NPZ bake. For this solver,
  scalar absorption and scattering default to 0.05. Link overrides take
  precedence over material labels. `transition` sets the requested Auralis
  crossover in Hz. The default is 1700 Hz. Room and device files use 16 kHz.
- The cache key includes mesh data, material coefficients, offsets, mount,
  directional sampling, radius, crossover, schema and Auralis version.
  Files are published by atomic rename. Use a fresh cache directory after
  changing native solver builds that share a version string.

## Runtime

When the same process has access to the Isaac Lab environment, use
`sensor = robot.attach(env, field, slots=1)` and
`sensor.observe(sources, dry)`. Register optional synthetic motor sources
with `robot.add_motor(body_name, joint_name)` before attachment. The body
origin moves with the articulation and joint velocity controls the sound.
Use emitters within three metres of the array. These simple gear harmonics
omit structure-borne vibration and secondary room reflections.

For separate environments, pass the printed device path into Isaac Lab.
A vectorized environment with a body named `head` and an existing
`signal(clock, block)` callback can be wrapped as follows.

```python
from auralis_isaac.lab import AcousticEnv

env = AcousticEnv(env, "runs/hoa/field.npz", device, signal,
                  link="head", asset="robot", slots=1)
obs, info = env.reset()
audio = obs["microphones"]
```

The callback returns room-local positions [batch, slots, 3] and dry
signals [batch, slots, samples]. The wrapper handles partial resets and
returns [batch, microphones, samples]. Optional `emitters=[("body", "joint")]`
and `calibration="fir.npz"` configure motors and electronics. Provide one
FIR row per channel. The existing G1 PPO network still expects four inputs
in front, left, rear, right order. See [validation](validation.md).
