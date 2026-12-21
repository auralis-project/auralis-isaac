# Spatial memory for acoustic homing

Use `--memory` with [the homing task](homing.md) to enable online mapping
and planning. Omitting the flag keeps the phase 7 controller. Both use the
same Auralis stream, two synchronized coded sources, bearing network and
G1 walking policy. The planner uses no additional trained weights.

## What the G1 remembers

Every 120 ms each robot integrates forward, lateral and yaw increments in
a frame anchored at its first scan. The simulation derives these increments
from consecutive root poses. This is ideal odometry. Drift, wheel slip,
inertial sensor errors and real microphone calibration remain untested.

The controller receives 72 local range measurements out to 3 m. It starts
with three empty 145 × 145 grids at 15 cm resolution. The grids track
obstacles, prior visits and evidence for the beacon. They stay fixed around
the start, covering about 10.8 m in each direction. The simulator retains
the scene geometry and true source coordinates for rendering and scoring.

A matched-filter peak gives a flight-time range estimate after subtracting
11 samples of device delay. This calibration assumes the tested 16 kHz G1
array. If the peak is weak or disagrees with the network, the update gives
less weight to bearing and retains more past evidence. These scores are
heuristics. They are not calibrated probabilities.

The planner expands obstacles by two grid cells and propagates travel costs
for 52 iterations. When the signal is uncertain, it rewards positions near
the boundary of observed free space. It looks up to four cells ahead,
adjusts the command for nearby obstacles and replans after each scan.
Two consecutive reliable measurements with flight-time range below 73 cm
and network range below 1.1 m trigger a stop decision.

## Paired simulation results

The evaluation reused the archived phase 7 baseline, seed 42, 24 trials
per scene, a 24 s budget and the 85 cm horizontal success threshold.
Development used apartments 101 and 102. An alternative that rewarded the
amount of unexplored space achieved 27/48 there, versus 34/48 for the
retained planner. The test scenes are repeated routes with different
emitter assignments and gains.

| Trials | Reactive | Spatial memory |
| --- | ---: | ---: |
| Procedural 201–204 | 41/96 | 51/96 |
| ProcTHOR 1, 7, 16 | 56/72 | 58/72 |
| ReplicaCAD staging scene | 4/24 | 13/24 |
| All | 101/192 | 122/192 |
| Initially no direct path | 26/80 | 27/80 |
| Initially direct path | 75/112 | 95/112 |

Of the paired trials, 39 changed from failure to success and 18 went the
other way. Wrong stops fell from 19 to zero. Resets increased from zero
to three. The remaining 67 memory trials timed out. On scene 203, the
controller succeeded in 17/24 trials with the requested code and 0/24
each with a switched code or muted input.

Most of the gain occurred with a direct path at the start. In the four
procedural apartments, both controllers solved 19/64 initially blocked
trials. The comparison includes the new stopping rule and steering
changes, so the numbers cannot isolate the effect of memory alone.
The [per-scene counts](memory-results.json) include regressions and
resets. A blocked start means the baked field contains no direct path
record at the initial probe for the target emitter.

## Reproduce

Prepare the fields, weights and reactive baseline from [phase 7](homing.md).
Use a free CUDA device and fresh output directories. Run in Bash from the
project root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LAB=runs/deps/IsaacLab/.venv/bin/python
R=runs/phase8
for s in 201 202 203 204 proc1 proc7 proc16 replica; do
    case "$s" in
        20*) folder=runs/phase6/scenes/$s ;;
        *) folder=runs/phase7/$s ;;
    esac
    "$LAB" -m auralis_isaac.homing --memory --scene "$folder" --out "$R/test-$s"
done
"$LAB" -m auralis_isaac.homing --memory --scene runs/phase6/scenes/203 \
    --out "$R/control203" --modes mute swap
python -m auralis_isaac.check_memory > "$R/paired.json"
python -m auralis_isaac.nav_replay "$R"/test-20? "$R"/test-proc? "$R"/test-proc16 \
    "$R"/test-replica "$R"/control203 --out "$R/replay.html"
python -m pytest -q
```

Open `runs/phase8/replay.html` in a browser. Uncheck **Show ground truth**
to hide the room geometry and emitter markers. The blue dots are accumulated
scan hits, the ring is the estimated beacon and the dashed line is the
steering target. The two initial frames warm up the audio stream. Saved
`plans` columns contain local x, y, yaw, estimated source x and y, and
steering target x and y. The `scans` tensor stores ranges in metres.
