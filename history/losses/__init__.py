from .complexity_loss import complexity_loss, covariance_eigenvalues
from .relation_loss import (normalized_off_diagonal, pairwise_distances, pixel_distances,
                            relation_loss)


def objective(group, rel, ent, alpha=0.1):
    """Select the gradient paths of one RSL ablation."""
    if group == "A":
        return rel.new_zeros(())
    if group in ("B", "E0"):
        return rel
    if group == "C":
        return ent
    if group in ("D", "E1"):
        return rel + alpha * ent
    raise ValueError(f"Unknown experiment group: {group!r}")


__all__ = ["complexity_loss", "covariance_eigenvalues", "normalized_off_diagonal",
           "objective", "pairwise_distances", "pixel_distances", "relation_loss"]
