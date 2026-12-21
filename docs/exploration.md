# Reinforcement learning for acoustic exploration

Run the G1 homing task with `--explore` to enable the experimental PPO
controller. The [phase 10 controller](generalization.md) remains available
through `--generalize`. The two visibility networks, bearing estimator,
Auralis fields and walking policy stay frozen.

## What changes

The policy chooses a strategy every 600 ms. The local planner continues
to update the map, steering and stop decision every 120 ms during walking.
The five available actions are spatial memory, the acoustic heading, a 60°
left or right offset from that heading, and exploration of a frontier with
no heading preference. All actions use the same obstacle and stop checks.

The 26 inputs include indicators of direct-path confidence, range
and signal timing cues, displacement since the last decision, 12 scan
samples relative to the acoustic heading and a one-hot previous action.
The actor sees no emitter coordinates, scene identifiers, graph or global
pose. The actor and value function use separate networks with two hidden
layers of 64 units. Initial logits give a small preference to the strategy
selected by the phase 10 confidence gate.

## Training and model selection

Training runs on 12 procedural and 10 imported layouts from the phase 10
training split. Each of five passes shuffles the 22 layouts. A PPO update
uses one layout and 128 parallel episodes of up to 40 decisions. The final
run therefore covers 14,080 training episodes. Auralis renders two coded
sources at each new listening point. The simulator resets the acoustic
history and uses the third 120 ms block. A planar kinematic model tracks
the command and clips motion to clear cells. It does not simulate leg
dynamics, head sway or motor noise. The subsequent Isaac Lab trials use
Newton physics, the walking G1, continuous four-channel audio and motor
noise.

The simulator alone uses shortest walking distances on a grid with 30 cm
clearance. The reward gives two points per metre of progress, subtracts
0.04 per decision and 0.12 for a fully blocked move, adds four for a
correct stop and subtracts two for an incorrect stop. A correct stop
is within 85 cm horizontally. Generalized advantage estimation uses
discount 0.98 and lambda 0.95. PPO uses clipping at 0.2, four passes and
a mini-batch size of 1,024. The training objective favours memory when
direct-path confidence exceeds 0.9 and recent displacement exceeds
17.5 cm. This regularizer is separate from the reported reward.

An initial pilot kept selecting a redundant action that invoked the
phase 10 gate. A second run with five actions and a shared actor and
critic representation favoured the acoustic heading. The retained
experiment separates the networks and adds the direct-tracking regularizer.
The pilot and shared-network checkpoints use earlier architectures.

Validation uses fixed draws on procedural scenes 101 and 102 and ProcTHOR
84, which also contributed to phase 10 calibration. The best **trained**
checkpoint by average return was update 66. Its return was 10.872 against
10.857 at initialization. Successful stops went from 80.73% to 80.47%.
The untrained policy holds the gate decision for 600 ms. Phase 10 normally
recomputes it every 120 ms. These validation numbers are simulator results.

## Walking evaluation

The [paired results](exploration-results.json) compare the same 24 trials
per scene as phase 10. The checker recomputes stop scores from poses and
compares source pairs, goals, initial distances and simulation settings.
Strategy counts exclude warm-up and frames after completion.
`different_from_gate` counts decisions that differ from the phase 10 rule
on the observations encountered by PPO. The runtime comparison includes
both the learned strategy and its longer decision interval.

For the same-interval comparison, the untrained update-zero network
selects the phase 10 gate every 600 ms. The checker verifies this on
every decision. The three groups share the same 24-second time limit.

| Successful stops | Phase 10 (120 ms) | Initial (600 ms) | PPO (600 ms) |
| --- | ---: | ---: | ---: |
| Procedural 201–204 | 90/96 | 86/96 | 94/96 |
| ProcTHOR 1, 7, 16 | 58/72 | 57/72 | 57/72 |
| ReplicaCAD | 14/24 | 12/24 | 14/24 |
| Existing benchmark | 162/192 | 155/192 | 165/192 |
| Existing blocked starts | 66/80 | 62/80 | 69/80 |
| Additional ProcTHOR 44, 82, 88 | 40/72 | 40/72 | 40/72 |
| Additional blocked starts | 23/48 | 23/48 | 23/48 |

Compared with phase 10 on the existing benchmark, seven failures became
successes and four successes became failures. Against update zero, PPO
gained 13 and lost three. The three additional layouts had identical
success flags across controllers. All scores reflect repeated routes
in simulation with synchronized beacons and ideal relative odometry.

Across 6,462 scored decisions, PPO chose spatial memory 3,791 times and
the acoustic heading 2,671 times. It differed from the gate at 187 of
these decision points. Greedy evaluation never selected a left or right
offset or frontier exploration. Training allowed sampling all five actions.
The result demonstrates learned switching between two strategies.
It provides no evidence of learned detours in these trials.

No robot stopped at an incorrect position on the 264 scored trials.
Two resets occurred on ProcTHOR 88, where phase 10 had none. On scene
203, muted audio gave zero successes and one reset. With the requested
code switched, all 24 robots stopped at the other emitter.

## Reproduce

Prepare the phase 10 fields, weights and reference trials. Use the project
environment on a free CUDA device and fresh output directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LAB=runs/deps/IsaacLab/.venv/bin/python
R=runs/phase11
.venv/bin/python -m auralis_isaac.explore_train --out "$R/model"
for s in 201 202 203 204 proc1 proc7 proc16 replica proc44 proc82 proc88; do
    case "$s" in
        20*) folder=runs/phase6/scenes/$s ;;
        proc44|proc82|proc88) folder=runs/phase10/$s ;;
        *) folder=runs/phase7/$s ;;
    esac
    "$LAB" -m auralis_isaac.homing --explore --scene "$folder" --out "$R/test-$s"
    "$LAB" -m auralis_isaac.homing --explore --scene "$folder" \
        --explorer "$R/model/update-0.pt" --out "$R/initial/test-$s"
done
"$LAB" -m auralis_isaac.homing --explore --scene runs/phase6/scenes/203 \
    --out "$R/control203" --modes mute swap
.venv/bin/python -m auralis_isaac.check_exploration --initial > "$R/paired.json"
.venv/bin/python -m auralis_isaac.nav_replay "$R"/test-*/ "$R/control203" --out "$R/replay.html"
.venv/bin/python -m auralis_isaac.curves
```

## Training curves

The optional `plots` dependencies support chart export. Run
`python -m auralis_isaac.curves --watch` during training to refresh the
files every ten seconds. Reload `runs/training.html` to see the latest
export. It works offline and includes available history for phases 6,
9, 10 and 11. The phase 6 data comes from TensorBoard scalars. Phase 9
logs stationary validation by epoch. Phase 10 reports only the last
mini-batch loss of each epoch for each network.

Phase 11 writes `runs/phase11/model/history.csv` after every update.
Each training point represents one layout. The orange line averages the
last 22 updates. Purple validation points average greedy runs on three
fixed layouts. The raw training and validation scores differ in action
sampling as well as scene composition. The PNG is `runs/phase11/curves.png`.
