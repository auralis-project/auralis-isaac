# Examples

## Isaac Sim

In the Auralis panel, select the static geometry root, microphone prim and
source prim. Enter an input WAV and an unused output path. **Record** starts
the timeline. **Stop** closes the mono WAV. **Listen** plays it on the host.

In Python, attach one microphone per channel with an optional local
`offset=(x, y, z)` in metres. Sources accept `gain`, `offset` and `loop`.
The live path renders omnidirectional channels. Pass a callback to
`scene.start(callback)` to receive every post-physics block as
`[channels, samples]` at 16 kHz by default. For manual stepping use
`scene.step(dt, time=usd_time_code)` without starting a session.

The static importer skips rigid bodies and attached subtrees. Use
`auralis:material` on a prim to override material inference. Stop and call
`scene.rebuild()` after editing geometry. Use a simple acoustic subtree
for large stages. The default field rebuilds synchronously after 15 cm of
motion. For known trajectories, call `scene.bake(source_xyz, receiver_xyz)`
with two arrays of sample points in metres, Z up, before starting.

## Isaac Lab

After launching Lab, add a sensor to your `InteractiveSceneCfg`.

```python
from auralis_isaac.lab_sensor import MicrophoneCfg

microphones = MicrophoneCfg(
    prim_path="{ENV_REGEX_NS}/Robot/head_link",
    field="field.npz", device_ir="head.sofa", link="head_link", slots=1,
)
```

After simulation initialization, bind the source callback once.

```python
def signal(env):
    return env.source_positions, env.dry_audio

sensor = env.scene["microphones"].bind(env, signal)
# After each control step
waveform = sensor.data.waveform
```

Provide tensors on the simulation device. Positions are room-local metres
`[envs, slots, 3]`. Dry blocks are `[envs, slots, samples]` with
`samples = sample_rate * env.step_dt`. Output is `[envs, microphones, samples]`.
The array uses Auralis device responses. See [sphere.py](sphere.py) for baking.

## Warehouse

Use the project's animated `Factory.usdc` with the G1 and forklift tracks.
The asset is separate from the source distribution. Run from the repository root.

```sh
python -m examples.warehouse runs/phase24/Factory.usdc
python -m examples.warehouse runs/phase24/Factory.usdc --headless
```

Adjust the RMS threshold and replay with the motor on or off. Each replay
recomputes the microphone signals before playback. The headless run checks
the silent control and writes USD, WAV and a 1080p MP4 under `runs/warehouse/`
using FFmpeg. Use `--output` to change the destination.

The demo blends recorded gait clips when the received signal crosses the
threshold. It uses a synthetic motor, two point microphones and acoustic
geometry for the floor and partition. The warehouse racks are visual only.

## Integration checks

With the package and pytest installed in Isaac Sim 6.3 and Isaac Lab 3.1,
run `python tests/kit_smoke.py` and `python tests/lab_smoke.py` separately.
Use Kit's bundled USD bindings in this environment.
