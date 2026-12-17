"""CLEAR-MOT style tracking metrics against pedestrian ground truth.

Depends only on numpy, so that offline evaluation tools can import it
without a ROS installation.

Conventions
-----------
* Only *visible* ground-truth targets count. Invisible ones are "don't care":
  not having a track for them is not a miss, and a track matched to one of
  them is not a false positive (nor a true positive).
* Matching per frame follows Bernardin & Stiefelhagen (CLEAR MOT): the previous
  truth->track correspondence is kept while both still exist and are closer
  than ``threshold``; the rest is assigned by minimum total distance among
  the assignments with the maximum number of matches.
* An identity switch is counted when a visible truth target is matched to a
  track different from the last one it was matched to *while visible* (also
  across gaps, and also when the change happened during the gap).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Largest problem (rows and columns) solved exactly; above it a greedy
# nearest-pair assignment is used.
EXACT_LIMIT = 8


@dataclass
class Frame:
    """One evaluation instant."""

    t: float
    truth: dict[int, tuple[float, float]]
    visible: set[int] = field(default_factory=set)
    tracks: dict[int, tuple[float, float]] = field(default_factory=dict)


def _assign_exact(cost, n_rows, n_cols):
    """Max-cardinality, then min-total-cost assignment (bitmask DP).

    ``cost[i][j]`` is ``None`` when the pair is not allowed. Returns a list of
    (row, col) pairs.
    """
    # state: used-column mask -> (matches, total cost, pairs)
    states = {0: (0, 0.0, ())}
    for i in range(n_rows):
        nxt = {}
        for mask, (cnt, tot, pairs) in states.items():
            options = [(mask, cnt, tot, pairs)]  # leave row i unmatched
            for j in range(n_cols):
                c = cost[i][j]
                if c is None or mask & (1 << j):
                    continue
                options.append((mask | (1 << j), cnt + 1, tot + c,
                                pairs + ((i, j),)))
            for m, k, t, p in options:
                cur = nxt.get(m)
                if cur is None or (k, -t) > (cur[0], -cur[1]):
                    nxt[m] = (k, t, p)
        states = nxt
    best = max(states.values(), key=lambda s: (s[0], -s[1]))
    return list(best[2])


def _assign_greedy(cost, n_rows, n_cols):
    """Greedy by smallest distance (approximate; used above EXACT_LIMIT)."""
    cand = sorted((cost[i][j], i, j) for i in range(n_rows)
                  for j in range(n_cols) if cost[i][j] is not None)
    used_r, used_c, pairs = set(), set(), []
    for _, i, j in cand:
        if i in used_r or j in used_c:
            continue
        used_r.add(i)
        used_c.add(j)
        pairs.append((i, j))
    return pairs


def _assign(gt_ids, gt_xy, tr_ids, tr_xy, threshold):
    """Match free truth ids to free track ids; returns {gt_id: (tr_id, d)}."""
    if not gt_ids or not tr_ids:
        return {}
    cost = []
    for g in gt_xy:
        row = []
        for t in tr_xy:
            d = math.hypot(g[0] - t[0], g[1] - t[1])
            row.append(d if d < threshold else None)
        cost.append(row)
    n_r, n_c = len(gt_ids), len(tr_ids)
    if n_r <= EXACT_LIMIT and n_c <= EXACT_LIMIT:
        pairs = _assign_exact(cost, n_r, n_c)
    else:
        pairs = _assign_greedy(cost, n_r, n_c)
    return {gt_ids[i]: (tr_ids[j], cost[i][j]) for i, j in pairs}


def evaluate(frames, threshold: float = 0.5) -> dict:
    """Compute CLEAR-MOT metrics over a sequence of frames.

    Returns a dict with ``gt_visible``, ``tp``, ``misses``,
    ``false_positives``, ``id_switches``, ``mota``, ``motp_m``, ``recall``,
    ``precision``, ``mean_tracks`` and ``frames``. Ratios whose denominator is
    zero are ``nan`` (never an exception).
    """
    mapping: dict[int, int] = {}   # current truth id -> track id
    last: dict[int, int] = {}      # truth id -> last track id it was matched to
    gt_visible = tp = misses = fp = idsw = 0
    dist_sum = 0.0
    n_tracks = 0
    n_frames = 0

    for fr in frames:
        n_frames += 1
        n_tracks += len(fr.tracks)

        # (1) keep previous correspondences that are still valid.
        cur: dict[int, tuple[int, float]] = {}
        for g, tid in mapping.items():
            if g in fr.truth and tid in fr.tracks:
                gx, gy = fr.truth[g]
                tx, ty = fr.tracks[tid]
                d = math.hypot(gx - tx, gy - ty)
                if d < threshold:
                    cur[g] = (tid, d)

        # (2) optimal assignment of the remaining targets.
        taken = {tid for tid, _ in cur.values()}
        free_g = sorted(g for g in fr.truth if g not in cur)
        free_t = sorted(t for t in fr.tracks if t not in taken)
        cur.update(_assign(free_g, [fr.truth[g] for g in free_g],
                           free_t, [fr.tracks[t] for t in free_t], threshold))

        # (3) count.
        for g in fr.truth:
            if g not in fr.visible:
                continue
            gt_visible += 1
            if g in cur:
                tid, d = cur[g]
                tp += 1
                dist_sum += d
                if g in last and last[g] != tid:
                    idsw += 1
            else:
                misses += 1
        for g, (tid, _) in cur.items():
            if g in fr.visible:          # only matches seen while visible count as "the last id": a swap that
                last[g] = tid            # happens during an occlusion must still be charged when it reappears
        matched_tracks = {tid for tid, _ in cur.values()}
        fp += sum(1 for t in fr.tracks if t not in matched_tracks)
        mapping = {g: tid for g, (tid, _) in cur.items()}

    nan = float("nan")
    return {
        "gt_visible": gt_visible,
        "tp": tp,
        "misses": misses,
        "false_positives": fp,
        "id_switches": idsw,
        "mota": 1.0 - (misses + fp + idsw) / gt_visible if gt_visible else nan,
        "motp_m": dist_sum / tp if tp else nan,
        "recall": tp / gt_visible if gt_visible else nan,
        "precision": tp / (tp + fp) if (tp + fp) else nan,
        "mean_tracks": n_tracks / n_frames if n_frames else nan,
        "frames": n_frames,
    }


def interpolate_truth(times, samples):
    """Ground-truth positions at arbitrary instants (linear interpolation).

    ``times``: query instants (e.g. track stamps).
    ``samples``: ``{id: (sample_times, sample_xy)}`` with ``sample_times``
    increasing (N,) and ``sample_xy`` (N, 2).

    Returns one ``{id: (x, y)}`` dict per query time. A target is omitted for
    instants outside its sampled interval (no extrapolation).
    """
    times = np.asarray(times, dtype=float)
    out = [dict() for _ in range(len(times))]
    for pid, (ts, xy) in samples.items():
        ts = np.asarray(ts, dtype=float)
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if len(ts) != len(xy) or len(ts) == 0:
            raise ValueError(f"sample times/positions mismatch for id {pid}")
        if np.any(np.diff(ts) <= 0):
            raise ValueError(f"sample times must be increasing for id {pid}")
        for k, t in enumerate(times):
            if t < ts[0] or t > ts[-1]:
                continue
            out[k][pid] = (float(np.interp(t, ts, xy[:, 0])),
                           float(np.interp(t, ts, xy[:, 1])))
    return out
