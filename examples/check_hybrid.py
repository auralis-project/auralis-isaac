"""compare CUDA Graphs with eager rendering and independent sources."""

import argparse
import json

import torch

from auralis_isaac.spatial import SpatialSensor


@torch.no_grad()
def check(args):
    n, slots = 64, 8
    torch.manual_seed(42)

    def sensor(count, graphs=True):
        return SpatialSensor(
            args.field, args.device, n, slots=count, device="cuda", cuda_graph=graphs
        )

    dense = sensor(slots, graphs=False)
    native = sensor(slots)
    single = sensor(1)
    src = torch.rand(n, slots, 3, device="cuda")
    src = src * src.new_tensor([0.8, 1.8, 0.6]) + src.new_tensor([1.1, 2.1, 1.1])
    pos = src.new_tensor([3.5, 3, 1.25]).expand(n, 3)
    mask = torch.arange(n, device="cuda") % 2 == 0
    # Compare against a separately rendered reference for every emitter.
    blocks = torch.randn(24, n, slots, 320, device="cuda")
    blocks[12].zero_()
    yaw = torch.rand(n, device="cuda") * (2 * torch.pi)

    def render(renderer, index):
        renderer.reset(slice(None))
        outputs = []
        for i, block in enumerate(blocks):
            if i == 12:
                renderer.reset(mask)
            angle = (yaw + 0.025 * i) / 2
            z = torch.zeros_like(angle)
            q = torch.stack((z, z, angle.sin(), angle.cos()), -1)
            outputs.append(renderer.render(pos, q, src[:, index] + i * 0.002, block[:, index]))
        return torch.stack(outputs)

    ref = render(dense, slice(None))
    mixed = render(native, slice(None))
    individual = sum(render(single, slice(i, i + 1)) for i in range(slots))
    if mixed[12, mask].abs().max() != 0 or mixed[12, ~mask].abs().max() == 0:
        raise AssertionError("Partial reset lost isolation")
    torch.testing.assert_close(mixed, individual, atol=1e-5, rtol=1e-4)
    error = (mixed - ref).norm() / ref.norm()
    if not error < 1e-3:
        raise AssertionError(f"Hybrid relative error {error}")
    print(
        json.dumps(
            {
                "environments": n,
                "sources": slots,
                "blocks": len(blocks),
                "relative_l2": error.item(),
                "sum_relative_l2": ((mixed - individual).norm() / mixed.norm()).item(),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", default="runs/hoa/field.npz")
    parser.add_argument("--device", default="runs/g1-bem.sofa")
    check(parser.parse_args())
