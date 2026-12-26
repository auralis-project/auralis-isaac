# Benchmarks

Run from the repo root with Isaac Sim 6.3, Isaac Lab 3.1 and `runs/g1-bem.sofa`.

```sh
python -m examples.crossing
python -m examples.crossing --length .045 --output runs/short.npz
for n in 1 16 256 1024 4096; do
    python benchmarks/scale.py "$n" runs/crossing.npz runs/g1-bem.sofa
    python benchmarks/scale.py "$n" runs/short.npz runs/g1-bem.sofa --order 1 --output runs/lite
done
python benchmarks/render.py runs/crossing.npz runs/g1-bem.sofa
```

Median / p95 in ms per 20 ms block. One source, four microphones, 16 kHz.
A6000 timings include Isaac Lab sensor updates. H100 timings cover audio rendering only.

| Envs | A6000 · order 2, 120 ms | A6000 · order 1, 45 ms | H100 NVL · order 2, 120 ms |
| ---: | ---: | ---: | ---: |
| 1 | 0.96 / 0.97 | 0.93 / 0.94 | 0.26 / 0.26 |
| 16 | 1.06 / 1.07 | 0.98 / 0.98 | 0.30 / 0.30 |
| 256 | 2.76 / 2.77 | 1.77 / 1.78 | 0.80 / 0.80 |
| 1024 | 7.94 / 7.96 | 4.35 / 4.41 | 2.30 / 2.33 |
| 4096 | 29.64 / 29.73 | 15.26 / 15.32 | 9.22 / 9.25 |

## PhysX demo

Requires `auralis-policy`, SONIC and G1 assets in `runs/phase13/`, `runs/phase24/Factory.usdc` and FFmpeg.

```sh
python -m examples.physical
python -m examples.physical --silent --output runs/silent
python -m examples.physical_render
```
