# Acoustic navigation across layouts

Use `--generalize` in the G1 homing task to run two [active listening](indirect.md)
networks with a shared confidence threshold. The [spatial memory](memory.md)
planner stays in control when they disagree on direct sound or have no clear
direction. The phase 8 and 9 flags still select their original controllers.

## Data and training

Auralis renders four microphone channels from two simultaneous coded sources
using the G1 BEM device response. Each stationary mixture supplies two
queries. Both models start from the phase 9 checkpoint and train for ten
epochs each with independent sampling with replacement. The 88,064 queries
include 36,864 procedural and 51,200 imported examples. The phase 7 bearing
network and G1 walking policy stay frozen.

| Purpose | Procedural scenes | ProcTHOR validation indices |
| --- | --- | --- |
| Training | 0–11 | 40, 41, 43, 45, 46, 48, 49, 76, 90, 99 |
| Calibration | 103, 104 | 81, 84 |
| Existing benchmark | 201–204 | 1, 7, 16 plus a separate ReplicaCAD scene |
| New walking tests | None | 44, 82, 88 |

These are project-specific splits within the converted ProcTHOR validation
collection. They do not constitute an official ProcTHOR benchmark. Imported
training layouts range from one to five rooms. Scene 44 has ten.

The imported scenes have three emitters and irregular acoustic probes.
A training label points ten grid steps along a shortest walking route
toward the requested emitter, stopping earlier if it reaches the source.
Dijkstra search uses the 10 cm raster with 32 cm clearance and prevents
diagonal corner cutting. The direct label comes from the nearest baked
probe. Training perturbs microphone positions by up to 12 cm per axis
and samples head and body angles. The robot only uses local range scans,
microphone signals, relative head orientation and relative odometry.

## Confidence

The ensemble averages the two distributions over 72 directions. The
length of their mean direction vector measures concentration on a 0–1
scale. A learned direction is eligible when concentration exceeds 0.65
and **both** direct-path scores fall below the calibrated threshold.
Near-stop confirmation and free-space checks still take precedence.

The threshold is the lower fifth percentile of direct examples across
the two calibration domains, capped at 0.5. This run yielded 0.46935.
On the imported calibration set the gate activated for 197 of 4,947
direct examples and 1,134 of 1,197 blocked examples. Among those 1,134,
940 headings were within 30° of the route label. These are stationary
calibration measurements. Both networks share training data and can
make the same mistake.

## Walking tests

The [results](generalization-results.json) list successes in phase 8, 9,
10 order and visibility errors in phase 9, 10 order. Each scene repeats
three targets with varying assignments and gains across 24 episodes.
Comparisons match the seed, assets, source pair, target and initial
distance and recompute first-stop success within 85 cm over 24 seconds.
The start label refers to the first acoustic probe. The prediction uses
the first decision after the two warm-up frames.

| Trials | Memory | Active listening | Ensemble |
| --- | ---: | ---: | ---: |
| Procedural 201–204 | 51/96 | 96/96 | 90/96 |
| ProcTHOR 1, 7, 16 | 58/72 | 41/72 | 58/72 |
| ReplicaCAD | 13/24 | 15/24 | 14/24 |
| Existing benchmark | 122/192 | 152/192 | 162/192 |
| Existing blocked starts | 27/80 | 66/80 | 66/80 |
| Existing direct starts | 95/112 | 86/112 | 96/112 |
| New ProcTHOR 44 | 8/24 | 0/24 | 8/24 |
| New ProcTHOR 82 | 22/24 | 16/24 | 23/24 |
| New ProcTHOR 88 | 10/24 | 9/24 | 9/24 |
| New layouts combined | 40/72 | 25/72 | 40/72 |
| New blocked starts | 23/48 | 8/48 | 23/48 |

On the existing benchmark, 18 failures became successes and eight
successes became failures compared with phase 9. False blockage predictions
at the start fell from 35 to one. ProcTHOR 1 recovered from 2/24 to 19/24.
Five of the six procedural losses occurred in apartment 204.

On the new layouts, all 25 phase 9 successes were retained and 15 more
trials succeeded. Total success matched phase 8. Four blocked starts in
scene 82 were misclassified as direct. In scene 44 the network recognized
all 24 blocked starts, yet only eight trials succeeded. Detecting blockage
alone does not solve route selection.

The ensemble had zero resets and zero wrong stops in the 264 scored trials.
On scene 203, muted input produced no stops and swapping the requested
code led all 24 robots to the other emitter. The simulation assumes
synchronized coded sources and ideal relative odometry. The comparison
combines new training data, two models and confidence gating. It cannot
isolate their individual contributions.

## Reproduce

Prepare the phase 8 and 9 runs, [converted scenes](scenes.md) and Isaac Lab
environment. Run from the repository root with a free CUDA device and fresh
output directories. Keep dataset assets under their respective licences.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R=runs/phase10
LAB=runs/deps/IsaacLab/.venv/bin/python
for i in 40 41 43 44 45 46 48 49 76 81 82 84 88 90 99; do
    .venv/bin/python -m auralis_isaac.transfer "runs/houses/procthor-0000$i.usdc" "$R/proc$i"
done
.venv/bin/python -m auralis_isaac.generalize --out "$R/model"
for s in proc44 proc82 proc88; do
    for mode in memory active; do
        "$LAB" -m auralis_isaac.homing "--$mode" --scene "$R/$s" --out "$R/$mode/test-$s"
    done
done
for s in 201 202 203 204 proc1 proc7 proc16 replica proc44 proc82 proc88; do
    case "$s" in
        20*) folder=runs/phase6/scenes/$s ;;
        proc44|proc82|proc88) folder="$R/$s" ;;
        *) folder=runs/phase7/$s ;;
    esac
    "$LAB" -m auralis_isaac.homing --generalize --scene "$folder" --out "$R/test-$s"
done
"$LAB" -m auralis_isaac.homing --generalize --scene runs/phase6/scenes/203 \
    --out "$R/control203" --modes mute swap
.venv/bin/python -m auralis_isaac.check_generalize > "$R/paired.json"
.venv/bin/python -m auralis_isaac.nav_replay "$R"/test-*/ "$R/control203" --out "$R/replay.html"
```

Open `runs/phase10/replay.html` to inspect the predictions. Gold indicates
an eligible learned heading and dashed blue shows the steering waypoint.
The saved confidence trace contains eligibility, direction concentration
and the higher of the two direct-path scores.
