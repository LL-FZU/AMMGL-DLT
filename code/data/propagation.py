"""Build graph inputs from a binary context matrix, independent of pair labels."""
import torch

MODES = ("legacy", "residual", "supported", "masked")


def supported_gip(profiles, gamma=1., threshold=None):
    """GIP among nodes with shared evidence, self loops, symmetric normalization."""
    shared = profiles @ profiles.T
    degree = shared.diagonal()
    dist = (degree[:, None] + degree[None, :] - 2 * shared).clamp_min_(0)
    scale = degree.mean().clamp_min(torch.finfo(profiles.dtype).eps)
    weight = dist.mul_(-gamma / scale).exp_()
    weight.masked_fill_(shared == 0, 0.)
    if threshold is not None:
        weight.masked_fill_(weight < threshold, 0.)
    weight.fill_diagonal_(1.)
    inv = weight.sum(1).rsqrt()
    return weight.mul_(inv[:, None]).mul_(inv[None, :])


@torch.no_grad()
def context_inputs(matrix, kind, gamma, threshold, exclude=None):
    """Remove every queried pair before deriving either graph. Never mutate a fold."""
    if exclude is not None:
        matrix = matrix.clone()
        matrix[exclude] = 0
    inputs = []
    if kind in ("full", "gcn"):
        inputs.extend((supported_gip(matrix, gamma, threshold),
                       supported_gip(matrix.T, gamma, threshold)))
    if kind in ("full", "gat_only"):
        inputs.append(matrix.nonzero().T.contiguous())
    return inputs
