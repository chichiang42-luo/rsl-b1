import torch


def pairwise_distances(samples, p=2):
    """Compute the ordinary L1 or L2 distance between flattened samples."""
    if samples.ndim < 2 or samples.shape[0] < 2 or p not in (1, 2):
        raise ValueError("Distances require at least two samples and p=1 or p=2.")
    flat = samples.flatten(1)
    if flat.dtype not in (torch.float32, torch.float64):
        flat = flat.float()
    # Direct differences preserve small distances between nearly identical images.
    return torch.cdist(flat, flat, p=p, compute_mode="donot_use_mm_for_euclid_dist")


@torch.no_grad()
def pixel_distances(x, p=2):
    """Compute fixed image distances; accelerate larger CPU L2 batches in FP64."""
    if p != 2 or x.device.type != "cpu" or len(x) < 26 or x.ndim < 2:
        return pairwise_distances(x, p)
    flat = x.flatten(1).double()
    centered = flat - flat[:1]
    gram = centered @ centered.T
    norms = gram.diagonal()
    sum_sq = norms[:, None] + norms[None, :]
    squared = sum_sq - 2 * gram
    # Long dot products can lose small differences by cancellation. Recompute
    # pairs within the roundoff bound using direct feature-space differences.
    margin = 4 * flat.shape[1] * torch.finfo(flat.dtype).eps * sum_sq
    rows, cols = torch.triu(squared <= margin, diagonal=1).nonzero(as_tuple=True)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    if rows.numel() > len(flat):
        return pairwise_distances(flat, p).to(dtype)
    distances = squared.clamp_min_(0).sqrt_()
    distances.fill_diagonal_(0)
    if rows.numel():
        close = torch.linalg.vector_norm(flat[rows] - flat[cols], dim=1)
        distances[rows, cols] = close
        distances[cols, rows] = close
    return distances.to(dtype)


def normalized_off_diagonal(distances, eps=1e-8):
    """Return all ordered nonself distances, divided by their own mean."""
    n = distances.shape[0]
    if distances.shape != (n, n) or n < 2 or eps <= 0:
        raise ValueError("Expected a square distance matrix, size >= 2, and eps > 0.")
    # The diagonal recurs every n+1 positions in row-major order.
    off = distances.flatten()[1:].reshape(n - 1, n + 1)[:, :n].reshape(-1)
    return off / off.mean().clamp_min(eps)


def relation_loss(x, z, p=2, eps=1e-8):
    """Match relative image distances to relative Euclidean embedding distances."""
    if x.shape[0] != z.shape[0]:
        raise ValueError("The image and embedding batch sizes must match.")
    target = normalized_off_diagonal(pixel_distances(x, p=p), eps)
    actual = normalized_off_diagonal(pairwise_distances(z, p=2), eps)
    return (target - actual).square().mean()
