# Acoustic validation

The current model reproduces low-frequency directional cues more accurately
than the high-frequency acoustic shadow. Increasing the directional sample
count alone can make the interpolator follow an inaccurate solver more closely.
These tests do not establish physical fidelity for a production robot.

## Reproduce

Follow [the G1 bake setup](g1.md) to prepare the Auralis CUDA environment
and the 16 kHz room. Install the additional dependencies. Choose one free
GPU. The two example modules print the cached device path on their last line.

```bash
python -m pip install -e '.[scenes,bake,validation,test]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.sphere > runs/sphere1700.log
python -m examples.sphere --transition 2300 > runs/sphere2300.log
python -m examples.hutubs > runs/head.log
python -m auralis_isaac.validation \
  --sphere "$(tail -1 runs/sphere1700.log)" "$(tail -1 runs/sphere2300.log)" \
  --head "$(tail -1 runs/head.log)"
python -m pytest -q
```

The report goes to `runs/validation/results.json`. The [reference run](validation-results.json)
used Auralis revision `00bc2ab` and an H100 NVL. All acoustic errors below
are mean absolute errors. Spectra use 125 Hz spacing from 250 to 7,625 Hz.
Directional magnitude subtracts each channel's mean dB over directions at
each frequency to remove common coloration. Interaural level difference
(ILD) is left minus right in dB. Interaural time difference (ITD) is the
negative unwrapped phase slope of left times conjugate right, divided by
2π, below 1,250 Hz. A known delay checks the sign and units.

## Rigid sphere

The [URDF example](../examples/sphere.py) approximates a rigid sphere of
radius 87.5 mm by 320 triangles with absorption 0.001 and zero scattering.
Two probes sit at ±130 mm on the y axis to keep reciprocal sources outside
the voxelized solid. Point sources are one metre from the centre. The
reference solves the exterior Neumann problem via a 48-term spherical
wave expansion at the actual probe radii, normalized by the free-field
centre pressure. See [Duda and Martens, 1998](https://www.ece.ucdavis.edu/cipic/wp-content/uploads/sites/12/2015/04/cipic_JASA_Nov_1998.pdf)
for the finite-distance spherical head model. Tests check the radial
derivative at the boundary, mirror symmetry and convergence to 64 terms.

The following results compare the 48 reserved solver responses directly
with theory before directional interpolation. Changing the crossover
changes both the finite difference grid and the hybrid frequency split.

| Crossover | ITD (µs) | ILD (dB) | 250–1250 Hz | 1250–2500 Hz | 2500–5000 Hz | 5000–7750 Hz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1700 Hz | 30.73 | 16.27 | 0.36 | 4.47 | 16.43 | 16.13 |
| 2300 Hz | 22.76 | 13.74 | 0.30 | 0.90 | 12.77 | 15.84 |

The last four columns show directional magnitude error in dB with exclusive
upper bounds. These two crossovers illustrate sensitivity. Establishing
numerical convergence requires more runs. The comparison includes meshing, solver error,
reference deconvolution and time gating.

At 2300 Hz, nested farthest-point subsets of the 128 directions give the
following results on the same 48 withheld directions.

| Directions | ITD vs solver (µs) | Directional dB vs solver | ITD vs theory (µs) | Directional dB vs theory |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 91.74 | 9.21 | 86.34 | 4.21 |
| 32 | 52.55 | 8.42 | 46.20 | 4.81 |
| 64 | 37.83 | 6.43 | 35.66 | 6.14 |
| 128 | 23.76 | 5.03 | 22.18 | 7.01 |

## Measured HRTFs

[Brinkmann et al., The HUTUBS HRTF database](https://doi.org/10.14279/depositonce-8487)
provides the pp1 scan and measured responses under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [example](../examples/hutubs.py) downloads the original PLY and SOFA
from the [SOFA archive](https://sofacoustics.org/data/database/hutubs/),
checks SHA-256, simplifies the scan to a closed mesh with 3 mm tolerance
(1,284 triangles in this run), and calculates a 128-direction response at
1.47 m. No raw subject files are included in this repository.

The simulated receivers are external proxies at ±130 mm. The measurement
uses the subject's ears. The scan omits the torso and simplification loses
pinna detail. The comparison therefore combines anatomy, placement and
solver errors. Individual capped geometric event filters had logged errors
up to 10.30% below 1 kHz. This is separate from the combined response error.

| Prediction | Directions | ITD (µs) | ILD (dB) | Directional dB | Directional dB below 1250 Hz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free field, same external array | 440 | 76.85 | 8.67 | 5.30 | 1.87 |
| Auralis head proxy | 440 | 66.87 | 10.92 | 8.00 | 1.10 |
| Interpolation of measured filters | 88 | 13.06 | 3.99 | 2.34 | 0.27 |

The last row holds out every fifth measured direction and uses the other
352 to test interpolation independently of the solver. The head proxy
improves timing and low-band directional error over the free field but
worsens broadband level and spectral errors. Investigate high-frequency
shadowing and receiver placement before relying on broadband level cues.

## GPU cost

One source, two microphones, 320 samples per block, fixed poses, ten
warmups and 50 timed blocks using CUDA events. Peak memory is the PyTorch
allocator peak including sensor setup. The benchmark excludes offline
baking, simulation physics, motor synthesis and training.

| Batch | ms per 20 ms block | Peak MiB |
| ---: | ---: | ---: |
| 1 | 2.98 | 188.71 |
| 256 | 2.51 | 262.76 |
| 1024 | 4.29 | 935.11 |

A separate Isaac Lab G1 run with 32 articulated robots, four microphones
and 20 steps returned [32, 4, 320] blocks with no resets or grid clipping.
