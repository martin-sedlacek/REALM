"""The Isaac Lab 3 boundary: its data arrays (ProxyArray) and its quaternion order."""
from __future__ import annotations

import numpy as np


def T(x):
    """An Isaac Lab 3 data array (ProxyArray) as a torch tensor."""
    return x.torch if hasattr(x, "torch") else x


def N(x):
    """An owned snapshot. CPU data needs a copy; a device-to-host transfer already owns its buffer."""
    x = T(x)
    if hasattr(x, "detach"):
        x = x.detach()
        return x.numpy().copy() if x.device.type == "cpu" else x.cpu().numpy()
    return np.array(x.numpy() if hasattr(x, "numpy") else x)


def snapshot_tensors(fields, dtype=None):
    """Pack fields into one owned host transfer, including heterogeneous clone-group shapes."""
    if not fields:
        return {}
    import torch

    tensors = {key: T(value) for key, value in fields.items()}
    packed = torch.cat([value.reshape(-1) for value in tensors.values()])
    host = packed.detach().cpu().numpy()
    if dtype is not None:
        host = host.astype(dtype, copy=False)
    result, offset = {}, 0
    for key, value in tensors.items():
        width = value.numel()
        result[key] = host[offset:offset+width].reshape(value.shape)
        offset += width
    return result


def slew_step(goal, cmd, rate):
    """``cmd`` moved toward ``goal`` by at most ``rate``: Newton slews targets, as MuJoCo-Warp has no velocity limit."""
    import torch

    return torch.minimum(torch.maximum(goal, cmd - rate), cmd + rate)


def lab_q(q_wxyz):
    """Our quaternions are wxyz (specs, registry, math); Isaac Lab 3 takes and returns xyzw."""
    w, x, y, z = (float(v) for v in q_wxyz)
    return (x, y, z, w)


def from_lab(q_xyzw):
    """Isaac Lab xyzw -> our wxyz (any leading shape)."""
    q = np.asarray(q_xyzw, float)
    return q[..., [3, 0, 1, 2]]
