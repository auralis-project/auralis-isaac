"""Compare multichannel device filters on reserved Auralis probes."""

import argparse
import json

import numpy as np
import torch

from .spatial import DirectionalIR, harmonics


def errors(pred, target):
    def delays(ir):
        i, j = torch.triu_indices(ir.size(1), ir.size(1), 1)
        peaks = ir.abs().argmax(-1)
        return peaks[:, i] - peaks[:, j]

    def spectrum(ir):
        return 20 * torch.fft.rfft(ir).abs().clamp_min(1e-4).log10()

    return {
        "relative_l2": float((pred - target).norm() / target.norm()),
        "peak_delay_mae_samples": float((delays(pred) - delays(target)).abs().float().mean())
        if pred.size(1) > 1
        else None,
        "magnitude_mae_db": float((spectrum(pred) - spectrum(target)).abs().mean()),
    }


def compare(baseline, dense):
    with np.load(baseline) as old, np.load(dense) as new:
        for key in ("fs", "latency", "offsets", "mount", "geometry"):
            np.testing.assert_array_equal(old[key], new[key])
        query = torch.tensor(new["test_directions"], dtype=torch.float32)
        target = torch.tensor(new["test_response"]).transpose(0, 1)
        directions = torch.tensor(new["directions"], dtype=torch.float32)
        if (query @ directions.T).max() > 1 - 1e-6:
            raise ValueError("Validation directions overlap with fitted samples")
        lookup = DirectionalIR(directions, torch.tensor(new["response"]))
        results = {}
        for name, data in (("original", old), ("dense_order_two", new)):
            pred = torch.einsum("dk,mkt->dmt", harmonics(query), torch.tensor(data["decoder"]))
            results[name] = errors(pred, target)
        results["dense_interpolation"] = errors(lookup(query), target)
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("dense")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
