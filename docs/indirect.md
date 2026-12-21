# Active listening for hidden beacons

The G1 can now choose where to listen again when it predicts a blocked
sound path. Run [homing](homing.md) with `--active` to enable this controller.
It includes [spatial memory](memory.md). The walking policy and phase 7
bearing estimator remain frozen.

## Training and control

Auralis renders two synchronized coded sources on the four-channel G1
array using the BEM device response and two neighbouring field probes.
Training uses 49,152 stationary mixtures sampled along graph edges in
apartments 0–11. Each mixture supplies two queries. A circular convolutional
network learns two labels from the nearest probe, the direction towards
the next graph waypoint and the presence of a direct path in the baked field.
The heading label skips a waypoint within 34 cm. The network learns by
supervised imitation. It receives no graph, probe IDs or source coordinates
while walking.

The input includes a 72-ray range scan, head-relative acoustic cues rotated
into the body frame, and the bearing network's predictions. Matched filtering
isolates the requested code. The controller measures energy differences
and phase-weighted delay agreement across all six microphone pairs before,
around and after the dominant peak. These windows can mix several arrivals.

Every 120 ms, a predicted direct-path score below 0.5 triggers a search
for free listening positions 0.45–2 m away. The planner favours the learned
direction, a distance near 1.2 m and unexplored surroundings. It penalizes
revisits. The phase 8 planner handles direct paths, near-stop confirmation
and cases with no valid candidates. Stop criteria are unchanged.

On 4,096 stationary queries in scenes 103 and 104 after 20 epochs, direct-path
classification accuracy was 99.83%. Of 2,261 blocked queries, 99.12% were
within 30° of the route label. This measures agreement with a graph in a
familiar layout family. It does not measure source bearing accuracy or
identify individual physical reflections. Walking development trials on
101 and 102 reached 48/48 targets, up from 34/48.

## Walking evaluation

The [paired counts](indirect-results.json) compare against archived phase 8
trajectories with seed 42, identical emitter pairs and goals, 24 trials per
scene, 24 s per trial and an 85 cm horizontal stop radius. A blocked start
means the target has no direct arrival at the initial probe.

| Trials | Spatial memory | Active listening |
| --- | ---: | ---: |
| Procedural 201–204 | 51/96 | 96/96 |
| ProcTHOR 1, 7, 16 | 58/72 | 41/72 |
| ReplicaCAD staging scene | 13/24 | 15/24 |
| All | 122/192 | 152/192 |
| Initially blocked | 27/80 | 66/80 |
| Initially direct | 95/112 | 86/112 |

Fifty failures became successes and twenty successes became failures.
Active listening had 38 timeouts, two resets and zero wrong stops.
The gain on hidden beacons came from the procedural family. On imported
scenes alone, initially blocked successes fell from 8/16 to 2/16.

At the first decision, the network classified 35 direct paths as blocked
across the imported scenes. In ProcTHOR 1 it predicted blockage on every
trial, including all 16 direct starts. Success there fell from 19/24 to
2/24. Treat the score as a learned heuristic. The benchmark repeats routes
with different source pairs and gains, uses ideal relative odometry and
requires synchronized beacons. Transfer to natural sounds and physical
hardware remains untested.

On scene 203, all 24 robots stopped at the requested beacon. With muted
input none stopped. Switching the requested code led all 24 to the other
beacon, verified from the first stop positions. The control file scores
these as wrong stops against the original goal.

## Reproduce

Prepare the assets and reference runs from [phase 8](memory.md). Run from
the repository root with a free CUDA device and fresh output directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LAB=runs/deps/IsaacLab/.venv/bin/python
R=runs/phase9
.venv/bin/python -m auralis_isaac.indirect --out "$R/model"
for s in 201 202 203 204 proc1 proc7 proc16 replica; do
    case "$s" in
        20*) folder=runs/phase6/scenes/$s ;;
        *) folder=runs/phase7/$s ;;
    esac
    "$LAB" -m auralis_isaac.homing --active --scene "$folder" --out "$R/test-$s"
done
"$LAB" -m auralis_isaac.homing --active --scene runs/phase6/scenes/203 \
    --out "$R/control203" --modes mute swap
.venv/bin/python -m auralis_isaac.check_memory --active --controls 203 > "$R/paired.json"
.venv/bin/python -m auralis_isaac.nav_replay "$R"/test-*/ "$R/control203" --out "$R/replay.html"
```

Open `runs/phase9/replay.html` in a browser. The gold line shows the most
likely learned direction. The dashed blue line shows the steering waypoint.
The first two frames warm up the stream. The saved `advice` tensor contains
72 direction logits and the predicted direct-path score for each robot
at each decision frame.
