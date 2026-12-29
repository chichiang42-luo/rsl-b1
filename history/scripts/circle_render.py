"""Exact lookup implementation of regular-grid supersampling and box averaging."""
import numpy as np

SIZE = 64
LOW, HIGH = 5.0, 24.0
SPLITS = ("train", "val", "test")
BIN_EDGES = np.linspace(LOW, HIGH, 77)  # 76 bins of width 0.25 pixel


class CircleRenderer:
    def __init__(self, scale: int = 64):
        if not 2 <= scale <= 256:
            raise ValueError("supersample must be between 2 and 256")
        self.scale = scale
        # In units of 1/(2S) from the center, subpixel centers have odd coordinates.
        axis = 2 * np.arange(32 * scale, dtype=np.int64).reshape(32, scale) + 1
        squares = axis ** 2
        y, x = np.tril_indices(32)
        # First subpixel count giving gray level >= j under round-half-up.
        ranks = ((2 * np.arange(1, 256) - 1) * scale**2 + 509) // 510 - 1
        self.thresholds = np.empty((len(y), 255), dtype=np.int64)
        for i, (row, col) in enumerate(zip(y, x)):
            distances = np.sort((squares[row, :, None] + squares[col]).ravel())
            self.thresholds[i] = distances[ranks]
        # Map all pixels to their canonical octant, including both center pixels.
        folded = np.abs(2 * np.arange(SIZE) - (SIZE - 1)) // 2
        row = np.maximum(folded[:, None], folded)
        col = np.minimum(folded[:, None], folded)
        self.indices = row * (row + 1) // 2 + col

    def bin_capacities(self) -> np.ndarray:
        """A bin starts with one image; each distinct interior threshold adds one."""
        events = np.unique(self.thresholds)
        limits = (2 * self.scale * BIN_EDGES) ** 2
        return (1 + np.searchsorted(events, limits[1:], side="left")
                - np.searchsorted(events, limits[:-1], side="right"))

    def render(self, radius: float) -> np.ndarray:
        if not LOW <= radius <= HIGH:
            raise ValueError("radius outside [5, 24]")
        limit = (2 * self.scale * radius) ** 2
        white = self.thresholds[:, -1] <= limit
        edge = (self.thresholds[:, 0] <= limit) & ~white
        levels = white.astype(np.uint8) * 255
        levels[edge] = np.count_nonzero(self.thresholds[edge] <= limit, axis=1)
        return levels[self.indices]
