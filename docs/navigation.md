# G1 acoustic navigation

The G1 walks through a furnished apartment towards a broadband beacon
while a second room emits low-pass noise. The robot knows its pose and
the walkable graph. It estimates the destination room from its four
microphones at each waypoint. The target coordinates and visibility
labels are available to the simulator and scorer only.

[Apartment generation](scenes.md) varies dimensions, furniture, materials
and door positions. All apartments have four rooms, open doors and a
central corridor. The controller assumes this topology and consistent
node numbering. It cannot explore an unmapped building.

## Reproduce

Follow the [G1 setup](g1.md) for Auralis `9498f0d`, Isaac Lab 3,
the minimal G1 USD and `runs/g1-bem.sofa`. Keep the mount sidecar.
Use a free GPU for each command. The first two commands use the bake
environment with scene extras. The gait and physical trials use the
separate Isaac Lab environment with RSL-RL 5.5.1 and trimesh.
Use fresh output directories for new runs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R=runs/phase6
LAB=runs/deps/IsaacLab/.venv/bin/python
python -m auralis_isaac.nav_scene "$R/scenes" {0..11} {101..104} {201..204}
python -m auralis_isaac.nav --out "$R/rooms42"
"$LAB" -m auralis_isaac.nav_walk --out "$R/gait"
for s in 201 202 203 204; do
    "$LAB" -m auralis_isaac.nav_lab --scene "$R/scenes/$s" \
        --rooms "$R/rooms42/rooms.pt" --walk "$R/gait/model_300.pt" \
        --out "$R/newton-$s"
done
python -m auralis_isaac.nav_replay "$R"/newton-20? --out "$R/replay.html"
```

Open `runs/phase6/replay.html` in a browser. Select an apartment, controller
and episode. Play the recorded path or use the slider. The audio preview
for episode one joins the left and right microphone clips without gaps.
The original WAVs contain front, left, rear and right channels with one
shared peak normalization. A muted trial generates silence.

To rerun the graph evaluation on the saved network, pass `--evaluate`
to `nav`. It replaces the evaluation files in the output directory.
Each row of a graph episode tensor records start, target, distractor,
first prediction, final node, stop flag, travelled metres, shortest
route metres and initial direct visibility. The leading axis indexes
test apartments in configuration order.

## Training and sensing

- The bake uses four emitters and eleven receiver positions per apartment.
  Auralis renders second-order Ambisonics at 16 kHz with 250 ms room
  responses, a 350 Hz crossover and the rigid G1 SOFA array.
- Seeds 0–11 supply 98,304 labelled listening examples. Scenes 101–104
  are reserved for development. Seeds 201–204 are held out for testing.
  The early four-scene experiment used seeds 0–3 and 101–104.
- The room network trains for 30 supervised epochs. Inputs include
  GCC-PHAT delays, relative and absolute levels and heading. The current
  node selects one of eleven output heads. The controller adds the new
  log probabilities to 40% of the previous scores. It follows the next
  edge towards the most likely room or signals stop at its anchor.
- Each observation uses an independent 120 ms recording following 120 ms
  of warm-up. The acoustic probe is fixed at the reached node, 1.25 m
  above the floor, with the simulated head orientation. Listening is
  instantaneous in the physics clock. The experiment omits motor noise,
  continuous audio between nodes and real microphone calibration.
- The velocity tracker trains separately using PPO with 4,096 Newton
  environments on flat ground. Checkpoint 200 failed the initial walking
  test. Checkpoint 300 completed 12/12 development trials in scene 101
  and was selected before the physical test. Training continues to 800
  iterations by default. The final exported policy is a separate artifact.
- At 50 Hz, the waypoint controller supplies body-frame velocity commands
  to the gait network. Newton advances the joints and collisions. Every
  six ticks the controller checks for arrival within 22 cm of the next
  waypoint. The simulator preserves the robot pose throughout the route.

## Physical simulation results

Seed 42, 48 G1 environments per apartment, fixed starting room 0,
16 trials per other target room and a 24 s budget. Success requires
a stop decision in the correct room within 65 cm horizontally of the
beacon before any reset. The trial ends at that decision. Sustained
standing after arrival is outside the measurement.

| Controller | Correct first prediction | Success | Initially blocked successes | Resets | Mean simulated time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Microphones | 114/192 | 192/192 | 128/128 | 0 | 11.94 s |
| Destination supplied | 192/192 | 192/192 | 128/128 | 0 | 11.95 s |
| Muted | 64/192 | 0/192 | 0/128 | 13 | 23.50 s |

The first legs lead out of the starting room for every destination.
Repeated listening can correct a wrong initial prediction before the
route branches. A blocked start means Auralis recorded no direct path
from the target to the starting probe. The physical test covers twelve
apartment–destination combinations with repeated acoustic draws.

## Graph results

This separate benchmark samples the starting room and traverses at most
seven edges with ideal motion. Each condition uses 1,024 episodes with
the same random seeds. SPL weights successful episodes by the ratio of
shortest graph distance to actual path length.

| Condition | Success |
| --- | ---: |
| Broadband target and low-pass distractor | 99.61% |
| Distractor amplitude doubled | 89.26% |
| Both sources broadband | 31.25% |
| Audio rolled across environments | 4.30% |
| Mono mix copied to all channels | 0% |
| Silence | 0% |

The standard condition reached 677/681 initially occluded targets and
0.996 SPL. In the two-broadband condition both sources have identical
signal statistics and the controller receives no reference identifying
the desired beacon. A target signature would be needed for that task.
