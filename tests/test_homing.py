from pathlib import Path

import numpy as np
import torch

from auralis_isaac.beacon import codes, signature, targets
from auralis_isaac.continuous import Continuous
from auralis_isaac.homing import RangeSensor, directions, guide
from auralis_isaac.nav_scene import layout
from auralis_isaac.transfer import collision_scene, raster, sample


def test_query_switch_recovers_two_delays_from_one_mix():
    reference = codes("cpu")
    torch.testing.assert_close(reference.square().mean(1), torch.ones(2))
    mix = reference[0].roll(60) + reference[1].roll(250)
    features = signature(mix.expand(2, 4, -1), reference)
    assert features.shape == (2, 169) and features.isfinite().all()
    torch.testing.assert_close(features[:, -1].exp(), torch.tensor([60.0, 250.0]), atol=8, rtol=0.0)
    assert signature(torch.zeros(2, 4, 1920), reference).isfinite().all()


def test_bearing_is_egocentric():
    direction, distance = targets(torch.tensor([[0.0, 2.0, 1.0]]), torch.tensor([torch.pi / 2]))
    torch.testing.assert_close(direction, torch.tensor([[1.0, 0.0]]))
    torch.testing.assert_close(distance, torch.tensor([5.0]).sqrt())


def test_range_guide():
    rays = directions("cpu")
    ranges = torch.full((2, len(rays)), 3.0)
    ranges[1, rays[:, 0] > 0.7] = 0.4
    command = guide(torch.tensor([[1.0, 0.0], [1.0, 0.0]]), ranges, rays, torch.full((2,), 3.0))
    assert command[0, 0] > 0.5 and command[0, 2] == 0
    assert command[1, 0] < command[0, 0] and command[1, 2].abs() > 0.5


def test_raster_and_rays(tmp_path):
    free, lo, res = raster(layout(101))
    robot, sources, nodes = sample(free, lo, res)
    assert len(sources) == 3 and len(nodes) > 3
    assert len(collision_scene(free, lo, res, {}).parts) > 0
    np.savez(tmp_path / "scan.npz", free=free, lo=lo, res=res)
    scan = RangeSensor(tmp_path, "cpu")
    p = torch.tensor([robot[:2]], dtype=torch.float32)
    a = scan.scan(p, torch.eye(3)[None])
    b = scan.scan(p, torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]))
    assert a.min() > 0.3 and a.max() <= 3.0
    torch.testing.assert_close(a.roll(-18, 1), b, atol=0.11, rtol=0.0)


def test_partial_stream_reset(monkeypatch):
    from types import SimpleNamespace

    from auralis_isaac import continuous

    class Fake:
        def __init__(self, *args, **kwargs):
            self.sensor = SimpleNamespace(block=320)

        def reset(self, ids):
            self.ids = ids

        def observe(self, sources, dry):
            self.motor_audio = dry.new_zeros(2, 4, 320)
            return dry[:, 0:1].expand(-1, 4, -1)

    monkeypatch.setattr(continuous, "G1Audio", Fake)
    signals = codes("cpu").reshape(2, 6, 320).transpose(0, 1)
    stream = Continuous(
        SimpleNamespace(num_envs=2),
        SimpleNamespace(scene=Path("."), device_ir="", motor_gain=0.0),
        torch.zeros(2, 2, 3),
        torch.ones(2, 2),
        None,
        signals,
    )
    for _ in range(3):
        stream.step()
    stream.reset(torch.tensor([True, False]))
    assert stream.clock.tolist() == [0, 3]
    assert stream.window[0].count_nonzero() == 0
    for _ in range(3):
        stream.step()
    torch.testing.assert_close(stream.window[1, 0], codes("cpu")[0])
    assert stream.window[0, :, :960].count_nonzero() == 0
