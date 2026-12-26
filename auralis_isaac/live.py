"""Stream moving USD sources through Auralis."""

from collections import OrderedDict
from dataclasses import dataclass
from math import gcd

import numpy as np

from .motion import Poses
from .robot import vector
from .usd import load_usd


def read_clip(path, rate):
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    fs, x = wavfile.read(path)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty audio")
    if x.dtype.kind in "iu":
        scale = 2 ** (8 * x.itemsize - 1)
        x = x.astype(float) / scale - int(x.dtype.kind == "u")
    if x.ndim == 2:
        x = x.mean(axis=1)
    d = gcd(rate, fs)
    return resample_poly(x, rate // d, fs // d).astype(np.float32)


@dataclass
class Source:
    path: str
    offset: np.ndarray
    clip: np.ndarray
    loop: bool
    gain: float

    def samples(self, start, count):
        ids = start + np.arange(count)
        x = self.clip[ids % len(self.clip)] * self.gain
        if not self.loop:
            x[ids >= len(self.clip)] = 0
        return x


class AcousticScene:
    """Bind microphones and WAV sources to a USD stage."""

    def __init__(
        self,
        stage,
        *,
        scope="/",
        sample_rate=16000,
        spacing=0.15,
        mapping=None,
        exclude=(),
        proxy=False,
        bounds=None,
        min_size=0.0,
        cache_size=4,
        ir_length=0.12,
    ):
        if (
            stage is None
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
            or spacing < 0
            or not np.isfinite(spacing)
            or ir_length <= 0
            or cache_size < 0
        ):
            raise ValueError("Invalid stage, sample rate or spacing")
        self.stage, self.scope = stage, scope
        self.sample_rate, self.spacing = sample_rate, spacing
        self.mapping, self.exclude = mapping, list(exclude)
        self.sources, self.microphones = [], []
        self.geometry = {"proxy": proxy, "bounds": bounds, "min_size": min_size}
        self.obstacles = {}
        self.cache_size = cache_size
        self.ir_length = ir_length
        self._fields = OrderedDict()
        self.array = None
        self.patterns = []
        self.field = self._room = self._session = None
        self.reset()

    @classmethod
    def from_stage(cls, stage=None, **options):
        if stage is None:
            import omni.usd

            stage = omni.usd.get_context().get_stage()
        return cls(stage, **options)

    def _attach(self, path, offset):
        if self._session or self.field is not None:
            raise RuntimeError("Stop and rebuild before changing attachments")
        if not self.stage.GetPrimAtPath(path):
            raise ValueError(f"Unknown prim {path}")
        return str(path), vector(offset)

    def add_microphone_array(
        self,
        path,
        *,
        preset="g1",
        device_ir=None,
        offset=(0, 0, 0),
        device="cpu",
        block=320,
        calibration=None,
        electronics=None,
        seed=0,
    ):
        """Attach a DRTF at the array centre."""
        from .array import Array

        if self.microphones:
            raise ValueError("Use one array per scene")
        attachment = self._attach(path, offset)
        self.array = Array(
            self.sample_rate, preset, device_ir, device, block, calibration, electronics, seed
        )
        self.microphones.append(attachment)
        return self.array

    def add_obstacle(self, path, *, loss_db=18.0):
        """Track an oriented bounding box with a specified transmission loss."""
        if not np.isfinite(loss_db) or loss_db < 0:
            raise ValueError("Invalid transmission loss")
        self.obstacles[self._attach(path, (0, 0, 0))[0]] = 10 ** (-loss_db / 20)

    def add_microphone(self, path, *, offset=(0, 0, 0), pattern="omni"):
        if self.array or pattern not in ("omni", "cardioid", "figure8", "hypercardioid"):
            raise ValueError("Use separate point microphones with supported patterns")
        self.microphones.append(self._attach(path, offset))
        self.patterns.append(pattern)
        return len(self.microphones) - 1

    def add_source(self, path, *, audio, offset=(0, 0, 0), gain=1.0, loop=True):
        if not np.isfinite(gain):
            raise ValueError("Invalid gain")
        source = Source(*self._attach(path, offset), read_clip(audio, self.sample_rate), loop, gain)
        self.sources.append(source)
        return source

    def positions(self, time=None, physics=None):
        """Return source and microphone arrays in metres, Z up."""
        poses = Poses(self.stage, time, physics)
        if not self.sources or not self.microphones:
            raise ValueError("Attach at least one source and microphone")
        src = np.array([poses.pose(s.path, s.offset)[0] for s in self.sources])
        frames = [poses.pose(*m) for m in self.microphones]
        mic = np.array([p for p, r in frames])
        self.rotations = np.array([r for p, r in frames])
        self.transmission = np.ones((len(src), len(mic)))
        for path, gain in self.obstacles.items():
            self.transmission[poses.blocked(path, src, mic)] *= gain
        self.last_positions = (src, mic)
        return src, mic

    def reset(self):
        if self.array:
            self.array.reset()
        self._loss = None
        self.cursor = 0
        self._fraction = 0.0
        self._previous = self._history = None
        self.waveform = np.empty(
            (self.array.channels if self.array else len(self.microphones), 0), np.float32
        )

    def rebuild(self):
        """Invalidate static geometry and the acoustic field."""
        if self._session:
            raise RuntimeError("Stop before rebuilding")
        self.field = self._room = None
        self._fields.clear()
        if self.array:
            self.array.stream = None
        self.reset()

    def load_field(self, path):
        """Use a native field baked for this stage."""
        import auralis as au

        if self._session:
            raise RuntimeError("Stop before replacing the field")
        field = au.AcousticField.load(path)
        if field.sample_rate != self.sample_rate:
            raise ValueError("Incompatible field sample rate")
        self.field = field
        self._anchors = None
        self.reset()

    def bake(self, sources, receivers):
        """Precompute the field over a known trajectory."""
        if self._session:
            raise RuntimeError("Stop before baking")
        self._bake(sources, receivers, True)
        self.reset()

    def prepare(self):
        """Build the initial field before starting physics."""
        if self.field is None:
            self._bake(*self.positions(0.0), False)

    def _bake(self, sources, receivers, fixed):
        import auralis as au

        if self._room is None:
            omit = (
                self.exclude
                + list(self.obstacles)
                + [m[0] for m in self.microphones]
                + [s.path for s in self.sources]
            )
            self._room = load_usd(
                self.stage,
                scope=self.scope,
                exclude=omit,
                mapping=self.mapping,
                static_only=True,
                **self.geometry,
            ).room()
        s, r = (np.unique(np.asarray(v, float), axis=0) for v in (sources, receivers))
        anchors = None if fixed else np.vstack((sources, receivers))
        if any(
            v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all() for v in (s, r)
        ):
            raise ValueError("Expected nonempty XYZ grids")
        key = (s.shape, s.tobytes(), r.shape, r.tobytes())
        if key in self._fields:
            self._anchors = anchors
            self.field = self._fields[key]
            self._fields.move_to_end(key)
            return
        sim = au.Simulation(
            self._room,
            [au.Source(s[0], name="source")],
            [au.Receiver(r[0], name="mic")],
            mode="advanced",
            ir_length=self.ir_length,
            ambisonic_order=2,
            engine={
                "fs": self.sample_rate,
                "n_rays": 600,
                "ism_order": 1,
                "fdtd": False,
                "diffraction": True,
                "max_edges": 8,
                "tail_seed": "fixed",
                "engine": "native",
            },
        )
        field = sim.bake_field(s, r, ambisonic_order=2)
        if field.sample_rate != self.sample_rate or not np.isfinite(field.responses).all():
            raise ValueError("Invalid Auralis field")
        self._anchors = anchors
        self.field = field
        if self.cache_size > 0:
            self._fields[key] = field
            if len(self._fields) > self.cache_size:
                self._fields.popitem(last=False)

    def step(self, dt, *, time=None, physics=None):
        """Advance by simulation seconds. Return channels by samples."""
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("Invalid simulation step")
        total = self._fraction + dt * self.sample_rate
        n = int(total + 1e-9)
        if n == 0:
            self._fraction = total
            return self.waveform[:, :0]
        src, mic = self.positions(time, physics)
        if self.field is None or (
            self._anchors is not None
            and np.linalg.norm(np.vstack((src, mic)) - self._anchors, axis=1).max() > self.spacing
        ):
            self._bake(src, mic, False)
        dry = np.stack([s.samples(self.cursor, n) for s in self.sources])
        if self.array:
            from scipy.spatial.transform import Rotation

            loss = self.transmission[:, 0]
            prev = self._loss if self._loss is not None else loss
            dry *= np.linspace(prev, loss, n, axis=1)
            q = Rotation.from_matrix(self.rotations[0]).as_quat()
            out = self.array.render(self.field, src, mic[0], q, dry)
            self._loss = loss
        else:
            out = self._points(src, mic, dry, n)
        self.cursor += n
        self._fraction = total - n
        self.waveform = out
        return out

    def _points(self, src, mic, dry, n):
        from scipy.signal import fftconvolve

        ir = np.asarray([[self.field.response(s, m)[:, 0] for m in mic] for s in src], np.float32)
        if self._history is None:
            self._history = np.zeros((len(src), ir.shape[-1] - 1), np.float32)
        direction = src[:, None] - mic[None]
        direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1.0e-9)
        cosine = (direction * self.rotations[None, :, :, 0]).sum(-1)
        alpha = np.array(
            [
                {"omni": 0, "cardioid": 0.5, "figure8": 1, "hypercardioid": 0.75}[p]
                for p in self.patterns
            ]
        )
        ir *= ((1 - alpha + alpha * cosine) * self.transmission)[..., None]
        x = np.concatenate((self._history, dry), axis=1)

        def render(h):
            return fftconvolve(x[:, None, :], h, mode="valid", axes=-1).sum(axis=0)

        out = render(ir)
        if self._previous is not None and not np.array_equal(ir, self._previous):
            out += (render(self._previous) - out) * np.linspace(1, 0, n, dtype=np.float32)
        self._history = x[:, n:].copy()
        self._previous = ir
        return out

    def start(self, callback=None):
        """Subscribe to Kit physics steps."""
        from .kit import Session

        self.stop()
        self.positions(0.0)
        self.prepare()
        self.reset()
        self._session = Session(self, callback)

    def stop(self):
        if self._session:
            self._session.close()
            self._session = None
