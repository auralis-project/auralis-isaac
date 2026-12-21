# Continuous listening and map-free homing

This experiment combines the G1 velocity policy from [navigation](navigation.md)
with Auralis 9498f0d. The high-level controller uses a known beacon reference,
four microphones, relative head orientation, rotation between decisions and
a simulated planar range scan. It has no waypoint graph, room identifiers,
absolute position or target coordinates. The simulator uses world coordinates
to render sound, cast rays, advance the robot and score trials.

## Results

All navigation runs used Isaac Lab 3.0, Newton, the G1 checkpoint at iteration
300 and seed 42. Each group repeats a small number of routes with different
signals or gains. Counts below describe simulated trials.

| Experiment | Result |
| --- | ---: |
| 7A continuous microphones, known graph, scene 101 | 24/24 |
| 7A continuous microphones, known graph, scene 201 | 24/24 |
| 7B select the queried bearing, sources more than 60° apart | 83.15% of 5,978 queries |
| 7C map-free, procedural 201 / 202 / 203 / 204 | 11 / 10 / 16 / 4 successes out of 24 each |
| 7D ProcTHOR validation indices 1 / 7 / 16 | 21 / 17 / 18 successes out of 24 each |
| 7D ReplicaCAD v3_sc0_staging_00 | 4/24 |

**7A.** Every 20 ms Auralis renders a 320-sample block at the moving
microphone centre with the head quaternion. Two-neighbour inverse-distance
interpolation supports irregular probe grids. Room and knee motor histories
persist across ticks. Knee speed controls synthetic harmonics at a gain
of 0.003. The phase 6 room classifier reads the latest 120 ms at waypoint
arrival. This comparison retains a broadband target, low-pass interferer
and known route graph. The later homing trials make decisions throughout
the walk.

**7B.** Two periodic, synchronized beacons share the full audible band up
to 8 kHz, with complementary frequency bins and fixed phase codes. A
matched filter extracts 41 taps around the strongest arrival, microphone
levels and delay. A supervised network predicts head-relative direction
and slant range. Training uses 98,304 labelled queries on stationary
mixtures from scenes 0–11. The evaluation queries both codes on the same
4,096 mixtures in scenes 201–204. The selection metric checks whether the
estimate is closer to the requested bearing than the competing one. Across
all 8,192 queries the median bearing error was 16.01°, with 4.28° for
direct paths and 58.80° for blocked paths. Range MAE was 0.51 m.
This requires a known signal and synchronized clock. Unseen voices and
uncoded sounds remain untested.

**7C.** The controller smooths the estimated bearing in the body frame.
It scores 72 candidate headings every 120 ms against a 3 m scan with
30 cm body clearance. A simulated range sensor samples geometry in the
physics environment. The controller gets only the local distances.
There is no global planner or persistent occupancy map. The robot signals
stop after two estimated ranges below 78 cm. Success requires stopping
within 85 cm horizontally of the target in 24 s without a reset.
The stop decision ends the evaluation. The 96 procedural trials had
41 successes, 15 premature stops, 40 timeouts and no resets. Scene 101
was used for development. In scene 203, switching to the distractor's
reference or muting the policy input gave 0/24 each, versus 16/24 with
the correct reference. WAV files contain the microphone signal before
these controls.

**7D.** The same network and controller ran without retraining. A floor
mask and projected obstacles define the largest connected walking region,
one start, three emitter sites and up to 80 acoustic probes. Newton uses
10 cm raster-derived box colliders. Auralis uses the imported acoustic
geometry. ProcTHOR uses furniture proxies and a 250 Hz hybrid crossover.
The first ProcTHOR scene was also used for an earlier pilot. The open
ReplicaCAD mesh uses geometric propagation only. Its ground reflection
calculation emitted intermediate numerical warnings. All archived
responses were finite and non-silent. Different geometry, solver modes
and travel distances limit comparisons between datasets. Interpolation
between sparse probes can mix responses across a wall.

## Reproduce

Follow the [phase 6 setup](navigation.md) including both Python environments,
the G1 SOFA array, `rooms42`, the velocity tracker and scenes. The Isaac Lab
environment also needs Shapely 2 and trimesh. Select an available CUDA
device. Use Bash in the repository root with fresh output directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LAB=runs/deps/IsaacLab/.venv/bin/python
R=runs/phase7
for s in 101 201; do
    "$LAB" -m auralis_isaac.nav_lab --continuous --scene runs/phase6/scenes/$s \
        --rooms runs/phase6/rooms42/rooms.pt --num-envs 24 --modes trained \
        --out "$R/continuous$s"
done
python -m auralis_isaac.beacon --out "$R/beacon"
for s in 201 202 203 204; do
    "$LAB" -m auralis_isaac.homing --scene runs/phase6/scenes/$s --out "$R/test-$s"
done
"$LAB" -m auralis_isaac.homing --scene runs/phase6/scenes/203 \
    --out "$R/control203" --modes swap mute
```

Generate the dataset USDs with the [scene converters](scenes.md) using
the ProcTHOR validation split and the ReplicaCAD staging scene. Keep source
assets and derived data under the relevant dataset licences.

```bash
for s in 1 7 16; do
    python -m auralis_isaac.transfer "runs/houses/procthor-$(printf '%06d' "$s").usdc" "$R/proc$s"
done
python -m auralis_isaac.transfer runs/replicacad/replica-000000.usdc "$R/replica"
for s in proc1 proc7 proc16 replica; do
    "$LAB" -m auralis_isaac.homing --scene "$R/$s" --out "$R/test-$s"
done
python -m auralis_isaac.nav_replay "$R"/test-20? "$R"/test-proc? "$R"/test-proc16 \
    "$R"/test-replica "$R"/control203 "$R"/continuous201 --out "$R/replay.html"
python -m pytest -q
```

Open `runs/phase7/replay.html` locally. The map is drawn for review.
The first episode of each mode includes a stereo preview of the left
and right channels. Four-channel WAVs retain a shared normalization.
The saved trace columns are x, y, yaw, estimated slant range, stop and
failure flags for homing. The graph trial uses the waypoint index in
column four. A trace is sampled every six control ticks.
