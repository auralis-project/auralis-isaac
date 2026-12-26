"""Stream moving USD sources through Auralis."""

from dataclasses import dataclass
from math import gcd

import numpy as np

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
        self, stage, *, scope="/", sample_rate=16000, spacing=0.15, mapping=None, exclude=()
    ):
        if stage is None or sample_rate <= 0 or spacing < 0:
            raise ValueError("Invalid stage, sample rate or spacing")
        self.stage, self.scope = stage, scope
        self.sample_rate, self.spacing = sample_rate, spacing
        self.mapping, self.exclude = mapping, list(exclude)
        self.sources, self.microphones = [], []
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

    def add_microphone(self, path, *, offset=(0, 0, 0)):
        self.microphones.append(self._attach(path, offset))
        return len(self.microphones) - 1

    def add_source(self, path, *, audio, offset=(0, 0, 0), gain=1.0, loop=True):
        if not np.isfinite(gain):
            raise ValueError("Invalid gain")
        source = Source(*self._attach(path, offset), read_clip(audio, self.sample_rate), loop, gain)
        self.sources.append(source)
        return source

    def positions(self, time=None, physics=None):
        """Return source and microphone arrays in metres, Z up."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        unit = UsdGeom.GetStageMetersPerUnit(self.stage)
        y_up = UsdGeom.GetStageUpAxis(self.stage) == "Y"
        cache = UsdGeom.XformCache(Usd.TimeCode.Default() if time is None else Usd.TimeCode(time))

        def position(path, offset):
            prim = self.stage.GetPrimAtPath(path)
            if not prim:
                raise ValueError(f"Detached prim {path}")
            mat = cache.GetLocalToWorldTransform(prim)
            if physics is not None:
                body = prim
                while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                    body = body.GetParent()
                if body:
                    pose = physics.get_rigidbody_transformation(str(body.GetPath()))
                    if pose["ret_val"]:
                        q = pose["rotation"]
                        world = Gf.Matrix4d(1).SetRotate(Gf.Quatd(float(q[3]), Gf.Vec3d(*q[:3])))
                        world.SetTranslateOnly(Gf.Vec3d(*pose["position"]))
                        mat = mat * cache.GetLocalToWorldTransform(body).GetInverse() * world
            p = np.asarray(mat.ExtractTranslation()) * unit + offset @ np.asarray(
                mat.ExtractRotationMatrix().GetOrthonormalized()
            )
            return p[[0, 2, 1]] * [1, -1, 1] if y_up else p

        if not self.sources or not self.microphones:
            raise ValueError("Attach at least one source and microphone")
        return (
            np.array([position(s.path, s.offset) for s in self.sources]),
            np.array([position(*m) for m in self.microphones]),
        )

    def reset(self):
        self.cursor = 0
        self._fraction = 0.0
        self._previous = self._history = None
        self.waveform = np.empty((len(self.microphones), 0), np.float32)

    def rebuild(self):
        """Invalidate static geometry and the acoustic field."""
        if self._session:
            raise RuntimeError("Stop before rebuilding")
        self.field = self._room = None
        self.reset()

    def bake(self, sources, receivers):
        """Precompute the field over a known trajectory."""
        if self._session:
            raise RuntimeError("Stop before baking")
        self._bake(sources, receivers, True)

    def prepare(self):
        """Build the initial field before starting physics."""
        if self.field is None:
            self._bake(*self.positions(0.0), False)

    def _bake(self, sources, receivers, fixed):
        import auralis as au

        if self._room is None:
            omit = self.exclude + [m[0] for m in self.microphones] + [s.path for s in self.sources]
            self._room = load_usd(
                self.stage, scope=self.scope, exclude=omit, mapping=self.mapping, static_only=True
            ).room()
        s, r = (np.unique(np.asarray(v, float), axis=0) for v in (sources, receivers))
        sim = au.Simulation(
            self._room,
            [au.Source(s[0], name="source")],
            [au.Receiver(r[0], name="mic")],
            mode="advanced",
            ir_length=0.12,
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
        self.field = field
        self._anchors = None if fixed else np.vstack((sources, receivers))

    def step(self, dt, *, time=None, physics=None):
        """Advance by simulation seconds. Return channels by samples."""
        from scipy.signal import fftconvolve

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
        ir = np.asarray([[self.field.response(s, m)[:, 0] for m in mic] for s in src], np.float32)
        if self._history is None:
            self._history = np.zeros((len(src), ir.shape[-1] - 1), np.float32)
        dry = np.stack([s.samples(self.cursor, n) for s in self.sources])
        x = np.concatenate((self._history, dry), axis=1)

        def render(h):
            return fftconvolve(x[:, None, :], h, mode="valid", axes=-1).sum(axis=0)

        out = render(ir)
        if self._previous is not None and not np.array_equal(ir, self._previous):
            out += (render(self._previous) - out) * np.linspace(1, 0, n, dtype=np.float32)
        self._history = x[:, n:].copy()
        self._previous = ir
        self.cursor += n
        self._fraction = total - n
        self.waveform = out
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
