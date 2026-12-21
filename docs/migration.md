# Native Auralis integration

The G1 uses Auralis `9498f0d` for hybrid streaming, room interpolation,
rigid microphone arrays and direct motor propagation. Isaac supplies pose,
joint velocity, dry signals, synchronization, reset masks and learning.
The optional streaming calibration FIR remains in Isaac. Follow the
[G1 setup](g1.md) to generate a native field and a SOFA device.

## Orientation on one H100

Each run used seed 42, 512 G1 environments and 60 PPO updates (30,720
episodes). Each evaluation used the same 1,024 held-out episodes. Success
requires less than 10° of final error with no reset or grid exit.

| Room field with rigid BEM | Mean final error | Success | Muted | Shuffled |
| --- | ---: | ---: | ---: | ---: |
| Historical NPZ | 2.876° | 100% | 1.76% | 10.45% |
| Native AcousticField | 2.867° | 100% | 2.64% | 10.64% |

Holding position yielded 32.52% success. This task tests orientation to
one source in a known simulated room. It does not establish transfer to
other rooms or physical robots. On 64 withheld BEM directions, interpolation
had 1.90 dB mean absolute magnitude error and 1.38 samples of interchannel
peak delay error. The solver warned about coarse high-frequency meshing.

For the native field, CUDA Graphs and eager rendering agreed exactly on
24 blocks across 64 environments with eight moving sources. Relative L2
error against eight independent streams was 1.30e-7. The test resets half
the environments after 12 blocks and checks the remaining tails.

## Earlier comparison with the previous renderer

The following measurements used the original room and frozen weights
from the migration assessment. The current comparison scripts retain
the native modes. The old renderer was removed after the comparison.

## Device and filter exchange

Use native `Device.compute_drtf` for new closed rigid devices. Keep a
separate path for absorptive or scattering surfaces. A rigid BEM solve
does not consume the per-material coefficients used by the current bake.
Inspect array clearance and mesh closure before selecting a solver.
Specify the solver explicitly when testing a sphere. Automatic selection
can choose the exact analytical solution, which would bypass the BEM test.

| Mean absolute error | Previous reference | Native GPU BEM |
| --- | ---: | ---: |
| Sphere, directional magnitude, 5–7.75 kHz | 15.84 dB | 0.50 dB |
| HUTUBS pp1, ITD | 66.87 µs | 44.18 µs |
| HUTUBS pp1, ILD | 10.92 dB | 7.20 dB |
| HUTUBS pp1, directional magnitude | 8.00 dB | 5.40 dB |

The sphere uses the same 48 withheld directions and an independent
Neumann reference. The head uses the archived directions, the same
interpolator and the same 440 measured directions as the
[original validation](validation.md). External probes, a simplified scan
and one subject limit generalization. BEM warned about fewer than six
elements per wavelength at the top of the band. The G1 convex shells also
triggered this warning. Mesh convergence needs a separate study.

The SOFA round trip preserved the 512-direction four-channel G1 array,
including filter samples, positions, generated channel names, directions,
distance, latency and sample rate. Keep the link name, local mount,
channel ordering, solver settings and asset fingerprint in a separate
robot manifest. The legacy archive uses [microphone, direction, time],
while Auralis uses [direction, microphone, time]. Keep the common delay
already present in the FIRs. Do not apply it a second time.

## Hybrid streaming in 9498f0d

The new renderer matches the existing dense renderer on the tested G1 task.
Use `hybrid=True`, `ambisonic_order=2`, `interpolation="simplex"`,
`direct_window=(4, 10)`, `crossfade=True` and `num_sources` equal to
the number of persistent source slots. The window is in samples at 16 kHz.
It recovers the direct signal from the old field without path records.
Simplex interpolation uses seven vertices of the joint source/receiver grid.

| Filters | Previous dense | Native hybrid | Success for both |
| --- | ---: | ---: | ---: |
| Original | 2.87538° | 2.87539° | 1024/1024 |
| Rigid BEM | 4.06213° | 4.06212° | 995/1024 |

These are mean final errors with the same frozen policy and 1,024 held-out
episodes per configuration. No resets or grid exits occurred. The comparison
keeps the existing room, motor synthesis and link transforms. Changing the
filters still shifts the policy's performance.

In a separate CUDA Graph test, 64 environments each streamed eight moving
sources to a rotating four-microphone array for 24 blocks. Relative waveform
L2 error was 1.92e-6 against the dense renderer and 1.31e-7 against the sum
of eight separately rendered streams. Resetting half the environments cleared
their histories while the others retained their tails.

## Streaming baseline in 9615a77

The existing 16 kHz room contains nine ACN/SN3D channels at each pair
of grid points. The comparison transposes these responses into
`AcousticField`. The archive lacks per-path filters. The initial benchmark
used single-node modes only. Its timings exclude the newer hybrid mode.

| Renderer | First actions matching the current renderer | ms per 320-sample block |
| --- | ---: | ---: |
| Previous dense renderer | 512/512 | 3.045 |
| Native nearest direction | 487/512 | 0.215 |
| Native first order | 203/512 | 0.416 |

One shared H100 NVL, 512 environments, one source, four microphones, ten
warmups and 100 timed blocks. Native modes used CUDA Graphs. Timing excludes
physics and motors. Each first action uses five blocks of the same dry
noise, fixed receiver centre, randomized source and yaw, and the original
dense policy. Alternate histories were cleared and checked for leakage.
This workload differs from 4,096 environments at 256 samples per block.

The native nearest mode applies one source bearing to the entire room
response. First-order mode rotates the first four room channels and
requires one neighbour. The current renderer separates the direct wave,
interpolates device filters and uses order two for the residual field.
Support for higher orders elsewhere in Auralis does not change this
specific streaming path.

## Closed-loop transfer

The original seed-42 checkpoint was frozen. Each cell covers the same
1,024 held-out episodes on 512 articulated G1s. Success requires final
bearing error below 10° with no reset or grid exit. Each device also
filters motor audio. The ankle controller, room grid, sampled noise and
source positions were unchanged. There were no resets or grid exits.

| Device filters | Renderer | Mean error | Success |
| --- | --- | ---: | ---: |
| Original | Previous dense | 2.88° | 100.00% |
| Original | Native nearest | 3.24° | 99.12% |
| Original | Native first order | 50.72° | 1.76% |
| Rigid BEM | Previous dense | 4.06° | 97.17% |
| Rigid BEM | Native nearest | 4.64° | 90.33% |
| Rigid BEM | Native first order | 30.88° | 12.21% |

The policy is sensitive to the renderer. These transfer scores measure
compatibility with the old policy. Use the independent sphere and measured
HRTFs to assess physical accuracy.

## Retraining with rigid BEM and native nearest

A fresh seed-42 PPO run used 512 robots for 60 updates (30,720 episodes).
On the same 1,024 held-out scenarios it reached 98.83% success with 3.20°
mean error, up from 90.33% transfer. The fixed torso scored 32.52%,
silence 1.76% and shuffled audio 8.89%. No trial reset or left the grid.
This tests frontal orientation in one room with one stationary broadband
source. It does not measure navigation or robustness across rooms.

## Reproduce the earlier comparisons

Use Auralis `9498f0d` in both environments from [the G1 setup](g1.md).
The bake environment also needs SOFAR, HDF5, PyTorch and the scene extras.
Prepare the original [validation assets](validation.md), including the
simplified head mesh, the 2300 Hz sphere archive and the head archive.
The frozen checkpoint is from the dense seed-42 run. Use the original
archives to avoid changing two inputs during the comparison.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.migration --field runs/legacy/field.npz --sphere "$SPHERE_NPZ" --head "$HEAD_NPZ"
python -m examples.g1_bem
python -m examples.check_hybrid --field runs/legacy/field.npz
LAB=runs/deps/IsaacLab/.venv/bin/python
"$LAB" -m examples.migration_lab --field runs/legacy/field.npz
"$LAB" -m examples.migration_lab --field runs/legacy/field.npz --retrain
```

The hybrid check prints its results. The other scripts share `--out` (default
`runs/migration`). The training run uses a fresh subdirectory and refuses
to overwrite previous weights.
