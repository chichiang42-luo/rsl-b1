import torch


def covariance_eigenvalues(z):
    """Ascending eigenvalues of the unbiased feature covariance."""
    if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 1:
        raise ValueError("Covariance requires [batch >= 2, dimensions >= 1].")
    with torch.autocast(device_type=z.device.type, enabled=False):
        if z.dtype not in (torch.float32, torch.float64):
            z = z.float()
        # Subtracting a reference first makes constant rows center to exact zeros.
        shifted = z - z[:1]
        centered = shifted - shifted.mean(dim=0)
        cov = (centered.T @ centered) / (z.shape[0] - 1)
        return torch.linalg.eigvalsh(cov).clamp_min(0)


def complexity_loss(z, eps=1e-8):
    """Natural-log spectral entropy of the linear covariance spectrum."""
    if eps <= 0:
        raise ValueError("eps must be positive.")
    eigenvalues = covariance_eigenvalues(z)
    probabilities = eigenvalues / eigenvalues.sum().clamp_min(eps)
    return -(probabilities * (probabilities + eps).log()).sum()
