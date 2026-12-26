# Auralis Isaac

Microphone arrays for Isaac Sim and Isaac Lab, powered by [Auralis](https://github.com/auralis-project/auralis).

Install in the Isaac Python environment with `python -m pip install -e .`.
Add the repository's `exts/` directory to Kit's extension search paths and
enable **Auralis Microphones**. For playback install `.[playback]` and PortAudio.

```python
from auralis_isaac import AcousticScene

scene = AcousticScene.from_stage(scope="/World/Room")
scene.add_microphone_array("/World/G1/head_link", preset="g1")
scene.add_source("/World/Forklift", audio="engine.wav")
scene.start()
```

The G1 preset uses a rigid sphere. Pass `device_ir="g1.sofa"` for a measured or simulated array.
Play the timeline, read `scene.waveform` and call `scene.stop()` when done.

- [Examples](examples/README.md)
- [Build a microphone array from a URDF](examples/sphere.py)
- [PhysX demo and sensor benchmarks](benchmarks/README.md)

Outside Kit, install `.[test]` and run `python -m pytest`.
