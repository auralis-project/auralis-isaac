"""Compare rendered impulse responses with direct time-domain Auralis convolutions."""

import argparse

import numpy as np

from auralis_isaac.spatial import SpatialSensor


def check(field, decoder, reference, device):
    sensor = SpatialSensor(field, decoder, 1, slots=1, device=device)
    with np.load(decoder) as data:
        filters = data["decoder"]
        for i, offset in enumerate(data["offsets"]):
            proj = data["directions"] @ offset
            near, far = data["response"][i, [proj.argmax(), proj.argmin()]]
            print(f"mic {i} near/far peak samples {abs(near).argmax()}/{abs(far).argmax()}")
    for path in [field, reference]:
        with np.load(path) as data:
            if "sources" in data:
                src = data["sources"][0]
                ir = data["ir"][0, 0]
            else:
                src = data["source"]
                ir = data["ir"][0]
            pos = data["receivers"][0]
        expected = np.array([sum(np.convolve(x, h) for x, h in zip(ir, row)) for row in filters])
        sensor.reset()
        x = sensor.offsets.new_zeros(1, 1, sensor.block)
        x[:, :, 0] = 1.0
        output = []
        for _ in range((expected.shape[1] + sensor.block - 1) // sensor.block):
            y = sensor.render(
                x.new_tensor(pos[None]),
                x.new_tensor([[0, 0, 0, 1.0]]),
                x.new_tensor(src[None, None]),
                x,
            )
            output.append(y[0].cpu().numpy().copy())
            x.zero_()
        actual = np.concatenate(output, axis=-1)[:, : expected.shape[1]]
        error = abs(expected - actual).max()
        correlation = (expected * actual).sum() / (
            np.linalg.norm(expected) * np.linalg.norm(actual)
        )
        peaks = abs(actual).argmax(-1) - abs(expected).argmax(-1)
        print(path, "max absolute error", error, "correlation", correlation, "peak offsets", peaks)
        if path == field:
            np.testing.assert_allclose(actual, expected, atol=2e-6)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("field")
    p.add_argument("decoder")
    p.add_argument("reference")
    p.add_argument("--device", default="cuda")
    check(**vars(p.parse_args()))
