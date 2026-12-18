"""Use FP64 matrix products in the independent, quantization-preserving CPU model."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import nemochonk_reference as reference


def project(x, weight):
    y = x.double() @ weight.double().T
    # Gate and output bypass Reference.linear and consume FP32.
    if weight.shape in ((512, 3072), (8192, 3072)):
        return y.float()
    _, e = torch.frexp(y)
    step = (e - 8).clamp_min(-133)
    return torch.ldexp(torch.ldexp(y, -step).round(), step).float()


if __name__ == "__main__":
    reference.project = project
    reference.main()
