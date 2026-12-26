# Auralis Isaac

Microphone arrays for Isaac Sim and Isaac Lab, powered by [Auralis](https://github.com/auralis-project/auralis).

Install in the Isaac Python environment with `python -m pip install -e .`.
Add the repository's `exts/` directory to Kit's extension search paths and
enable **Auralis Microphones**. For playback install `.[playback]` and PortAudio.

```python
from auralis_isaac import AcousticScene

scene = AcousticScene.from_stage(scope="/World/Room")
scene.add_microphone("/World/G1/head_link")
scene.add_source("/World/Forklift", audio="engine.wav")
scene.start()
```

Play the timeline, read `scene.waveform` and call `scene.stop()` when done.

- [Live audio, Isaac Lab and warehouse demo](examples/README.md)
- [Build a microphone array from a URDF](examples/sphere.py)

Outside Kit, install `.[test]` and run `python -m pytest`.
