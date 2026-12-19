from functools import lru_cache

import numpy as np

# BGR backgrounds; art may be highlighted, so normalize each channel.
BG = {
    "C": (106, 105, 104),
    "B": (99, 91, 30),
    "A": (160, 54, 90),
    "S": (22, 153, 182),
    "Z": (65, 52, 181),
}


@lru_cache(1)
def projection():
    r = np.random.default_rng(9232571)
    return (r.normal(size=(16 * 16 * 3, 192)) / np.sqrt(192)).astype("f")


GRADIENT = np.linspace(-1, 1, 16, dtype="f").reshape(1, 16, 1, 1)
GRADIENT_POWER = (GRADIENT * GRADIENT).mean()


def embedding(tiles):
    a = np.asarray(tiles, dtype=np.float32).reshape(-1, 16, 16, 3)
    # Discard the background mean and linear brightness gradients.
    a = a - a.mean((1, 2), keepdims=True)
    y = GRADIENT
    a -= y * (a * y).mean((1, 2), keepdims=True) / GRADIENT_POWER
    code = a.reshape(len(a), -1) @ projection()
    return code / np.maximum(0.001, np.linalg.norm(code, axis=1)[:, None])


@lru_cache(1)
def basis():
    return np.random.default_rng(351).normal(size=(16 * 16 * 3, 384)).astype("f")


def feature(raw):
    m = np.array(raw, dtype="f").reshape(-1, 16, 16, 3)
    m -= m.mean((1, 2), keepdims=True)
    y = np.linspace(-1, 1, 16, dtype="f").reshape(1, 16, 1, 1)
    m -= y * (m * y).mean((1, 2), keepdims=True) / (y * y).mean()
    g = m.mean(3, keepdims=True)
    m = 0.65 * m + 0.35 * g
    a = m.reshape(len(m), -1) @ basis()
    return a / np.maximum(0.001, np.linalg.norm(a, axis=1, keepdims=True))


def catalog_features(chips):
    """Ignore the catalogue's lower-right Z badge in both domains."""
    a = np.array(chips, dtype="f", copy=True)
    # Fill the corner with the patch mean so the badge cannot vote.
    a[:, 10:, 10:] = a[:, :10].mean((1, 2), keepdims=True)
    return embedding(a), feature(a)
