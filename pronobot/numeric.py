"""From percentiles or per-value probabilities to the curve that Metaculus accepts."""
import numpy as np


def location(x, low, high, zero):
    """Position of a value on the question's axis: 0 is the lower bound and 1 is the upper bound."""
    x = np.asarray(x, dtype=float)
    if zero is None:
        return (x - low) / (high - low)
    ratio = (high - zero) / (low - zero)
    inside = np.maximum((x - low) * (ratio - 1) + (high - low), 1e-12 * abs(high - low))
    return (np.log(inside) - np.log(high - low)) / np.log(ratio)


def standardize(cdf, open_low, open_high):
    """Metaculus rules: a little probability everywhere, no spike above the limit, exact ends."""
    cdf = np.clip(np.asarray(cdf, dtype=float), 0, 1)
    n = len(cdf) - 1
    a = float(cdf[0]) if open_low else 0.0
    b = float(cdf[-1]) if open_high else 1.0
    a, b = (max(a, 0.0015) if open_low else 0.0), (min(b, 0.9985) if open_high else 1.0)
    if b - a < 0.02:  # Nearly everything is outside the range.
        mid = min(max((a + b) / 2, 0.0115), 0.9885)
        a, b = (mid - 0.01 if open_low else 0.0), (mid + 0.01 if open_high else 1.0)
    pmf = np.maximum(np.diff(cdf), 0)
    total = pmf.sum()
    pmf = pmf / total if total > 1e-9 else np.full(n, 1 / n)
    inside = b - a
    floor = max(0.0102 / n, 6e-5)  # The official minimum is 0.01 / n.
    floor = min(floor, 0.5 * inside / n)
    cap = 0.2 * (200 / n) * 0.95
    target = inside - floor * n
    step = pmf * target
    if cap < 1:
        room = cap - floor
        for _ in range(200):
            over = np.maximum(step - room, 0).sum()
            if over < 1e-12:
                break
            step = np.minimum(step, room)
            free = step < room - 1e-15
            if not free.any():
                break
            # The excess goes next to the spike first, where the forecast already is.
            weight = np.where(free, step + 1e-6 + neighbours(step, room), 0)
            step = step + over * weight / weight.sum()
    step = np.minimum(step, max(cap - floor, 0) if cap < 1 else 1) + floor
    step *= inside / step.sum()
    out = np.round(a + np.concatenate([[0], np.cumsum(step)]), 10)
    out[0], out[-1] = a, b
    return out.tolist()


def neighbours(step, room):
    full = (step >= room - 1e-15).astype(float)
    side = np.zeros_like(full)
    side[:-1] += full[1:]
    side[1:] += full[:-1]
    return side


def from_percentiles(points, q):
    """points: {percentile 0-100: value}. Returns the curve at every position of the axis."""
    p = np.array(sorted(float(k) for k in points)) / 100
    v = np.array([float(points[k]) for k in sorted(points, key=float)])
    if len(p) < 3 or not np.isfinite(v).all():
        raise ValueError('not enough percentiles')
    v = np.maximum.accumulate(v)
    low, high = float(q['low']), float(q['high'])
    if v[0] > high + 3 * (high - low) or v[-1] < low - 3 * (high - low):
        raise ValueError('the values are far outside the range, probably another unit')
    x = location(v, low, high, q['zero'])
    # Repeated values are a real spike: separate them a little so that the curve keeps growing.
    gap = 1e-6
    for i in range(1, len(x)):
        x[i] = max(x[i], x[i - 1] + gap)
    grid = np.linspace(0, 1, q['bins'] + 1)
    # Tails: exponential decay beyond the last percentiles.
    spread_low = max(x[2] - x[0], 1e-3)
    spread_high = max(x[-1] - x[-3], 1e-3)
    cdf = np.interp(grid, x, p)
    left, right = grid < x[0], grid > x[-1]
    cdf[left] = p[0] * np.exp((grid[left] - x[0]) / spread_low)
    cdf[right] = 1 - (1 - p[-1]) * np.exp(-(grid[right] - x[-1]) / spread_high)
    return np.maximum.accumulate(cdf)


def centers(q):
    """Value at the middle of each bin of a discrete question."""
    step = (float(q['high']) - float(q['low'])) / q['bins']
    return [round(float(q['low']) + (i + 0.5) * step, 6) for i in range(q['bins'])]


def from_bins(probs, below, above, q):
    probs = np.maximum(np.asarray(probs, dtype=float), 0)
    below, above = max(float(below or 0), 0) * q['open_low'], max(float(above or 0), 0) * q['open_high']
    total = probs.sum() + below + above
    if len(probs) != q['bins'] or probs.sum() <= 0 or not np.isfinite(total):
        raise ValueError('bad list of probabilities')
    return np.concatenate([[below], below + np.cumsum(probs)]) / total
