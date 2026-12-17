"""Multi-object tracker with ML-RANSAC data association (numpy only, no ROS).

Follows Algorithm 1 of Bahraini, Rad and Bozorg, "SLAM in Dynamic Environments: A Deep Learning Approach for Moving
Object Tracking Using ML-RANSAC Algorithm", Sensors 19(17):3699, 2019: constant-velocity Kalman filter per object,
individual compatibility by Mahalanobis distance, direct update of unambiguous pairs, RANSAC hypotheses for the
ambiguous ones, a growing gate for leftovers, and creation / deletion of tracks.

Unlike the paper the tracks are decoupled from the robot pose (the map is known), so this module only needs the
measurements already expressed in the map frame.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

H = np.hstack([np.eye(2), np.zeros((2, 2))])


@dataclass
class TrackerParams:
    """Tracker settings; the defaults are the ones documented in the package config."""
    accel_sigma: float = 1.0            # sigma_a of the white-noise acceleration model (m/s^2); not given in the paper
    gate_chi2: float = 9.21             # Mahalanobis gate on M^2 (2 dof, 99 %)
    gate_growth: float = 4.0            # gate factor per extra round, on M^2 (2x in sigma)
    gate_rounds: int = 2                # rounds with a growing gate for what is still unassigned
    ransac_p: float = 0.99              # probability of drawing at least one outlier-free sample
    ransac_outlier_ratio: float = 0.5   # assumed fraction of wrong pairs
    ransac_sample: int = 1              # pairs per random sample
    max_hypotheses: int = 50
    exhaustive_limit: int = 720         # enumerate every assignment when there are at most this many
    init_velocity_sigma: float = 1.5    # std of the unknown initial velocity (m/s)
    confirm_hits: int = 3               # detections needed to confirm a track
    tentative_timeout: float = 1.0      # s without update before an unconfirmed track is dropped
    max_coast: float = 5.0              # s without update before a confirmed track is dropped (paper)
    moving_speed: float = 0.3           # m/s above which a track counts as moving
    moving_chi2: float = 6.0            # ... and only if v' Pv^-1 v exceeds this (velocity significant vs its covariance)
    lost_after: float = 0.5             # s without update after which a confirmed track stops taking detections directly
    coast_min_hits: int = 6             # with consecutive_confirm: a track with fewer detections is dropped at its first miss
    consecutive_confirm: bool = True    # an unconfirmed track that misses one set of detections is dropped at once
    seed: int = 0


@dataclass
class Detection:
    """One measurement: position in the map frame and its 2x2 covariance."""
    z: np.ndarray
    R: np.ndarray


@dataclass
class Track:
    id: int
    x: np.ndarray                       # (x, y, vx, vy)
    P: np.ndarray                       # 4x4
    hits: int
    created: float
    last_update: float
    confirmed: bool = False
    moving_speed: float = 0.3
    moving_chi2: float = 6.0
    t_state: float = field(default=0.0, repr=False)     # time the state x, P refers to

    @property
    def speed(self) -> float:
        return float(math.hypot(self.x[2], self.x[3]))

    @property
    def moving(self) -> bool:
        """Faster than `moving_speed` AND significant against the velocity covariance.

        Right after a track is born the velocity is mostly the prior plus measurement noise: a static object with a
        jittery centroid would otherwise look like it moves for a while. v' Pv^-1 v is chi-square with 2 dof.
        """
        if self.speed <= self.moving_speed:
            return False
        v = self.x[2:]
        return float(v @ np.linalg.solve(self.P[2:, 2:], v)) > self.moving_chi2


def transition(dt: float) -> np.ndarray:
    f = np.eye(4)
    f[0, 2] = f[1, 3] = dt
    return f


def process_noise(dt: float, accel_sigma: float) -> np.ndarray:
    a, b, c = dt ** 4 / 4.0, dt ** 3 / 2.0, dt ** 2
    return accel_sigma ** 2 * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])


def n_hypotheses(p: float, eps: float, q: int) -> int:
    """Number of RANSAC samples so that, with probability p, at least one has q pairs that are all correct.

    n = ceil(log(1 - p) / log(1 - (1 - eps)^q)), eps being the expected fraction of wrong pairs.
    """
    if not 0.0 < p < 1.0 or not 0.0 <= eps < 1.0 or q < 1:
        raise ValueError(f"invalid RANSAC settings p={p} eps={eps} q={q}")
    if eps == 0.0:
        return 1
    # tiny tolerance so that an exactly-integer quotient is not bumped up by rounding error
    return max(1, math.ceil(math.log(1.0 - p) / math.log(1.0 - (1.0 - eps) ** q) - 1e-9))


def mahalanobis_matrix(zp: np.ndarray, Pp: np.ndarray, z: np.ndarray, R: np.ndarray) -> np.ndarray:
    """M^2 for every (track, detection): zp (m,2), Pp (m,2,2) predicted position block, z (n,2), R (n,2,2)."""
    S = Pp[:, None] + R[None]                                   # (m, n, 2, 2), symmetric
    nu = z[None] - zp[:, None]                                  # (m, n, 2)
    a, b, d = S[..., 0, 0], S[..., 0, 1], S[..., 1, 1]
    det = a * d - b * b
    if np.any(det <= 0.0):
        raise ValueError("innovation covariance is not positive definite (check the detection covariances)")
    return (d * nu[..., 0] ** 2 - 2.0 * b * nu[..., 0] * nu[..., 1] + a * nu[..., 1] ** 2) / det


def _enumerate(rows_cols: List[List[int]], limit: int) -> Optional[List[List[Tuple[int, int]]]]:
    """Every one-to-one assignment (partial ones included) or None if there are more than `limit` of them."""
    out: List[List[Tuple[int, int]]] = []
    n = len(rows_cols)

    def rec(r, used, cur):
        if len(out) > limit:
            return
        if r == n:
            out.append(list(cur))
            return
        rec(r + 1, used, cur)                                   # row r left unassigned
        for c in rows_cols[r]:
            if c not in used:
                used.add(c)
                cur.append((r, c))
                rec(r + 1, used, cur)
                cur.pop()
                used.discard(c)

    rec(0, set(), [])
    return None if len(out) > limit else out


def ransac_assign(M2: np.ndarray, compatible: np.ndarray, rng: np.random.Generator,
                  params: TrackerParams) -> List[Tuple[int, int]]:
    """One-to-one (track row, detection column) assignment of maximum consensus for an ambiguous set.

    In the paper a hypothesis is scored after updating the joint state with it, because the shared robot pose
    couples the objects. Here every track is independent, so updating with one pairing cannot change whether another
    pairing is compatible: the consensus of a hypothesis is simply the number of its pairs inside the gate. Ties are
    broken by the lowest summed M^2.

    Small sets (at most `exhaustive_limit` assignments) are enumerated, which is RANSAC with every sample drawn.
    Larger ones use `n_hypotheses` seeded samples of `ransac_sample` compatible pairs, each completed greedily by
    the lowest M^2 among the compatible pairs left. Equal inputs and generator state give equal output.
    """
    compatible = np.asarray(compatible, dtype=bool)
    pairs = [(int(i), int(j)) for i, j in zip(*np.nonzero(compatible))]
    if not pairs:
        return []

    def score(assignment):
        return (-len(assignment), sum(float(M2[i, j]) for i, j in assignment))

    rows_cols = [list(np.nonzero(compatible[i])[0]) for i in range(compatible.shape[0])]
    exhaustive = _enumerate(rows_cols, params.exhaustive_limit)
    if exhaustive is not None:
        return sorted(min(exhaustive, key=score))

    n = min(params.max_hypotheses, n_hypotheses(params.ransac_p, params.ransac_outlier_ratio, params.ransac_sample))
    q = max(1, min(params.ransac_sample, len(pairs)))
    if q == 1:
        seeds = [[pairs[k]] for k in rng.permutation(len(pairs))[:n]]     # distinct seeds, none drawn twice
    else:
        seeds = [[pairs[k] for k in rng.choice(len(pairs), size=q, replace=False)] for _ in range(n)]

    best, best_score = None, None
    for seed in seeds:
        chosen: List[Tuple[int, int]] = []
        rows, cols = set(), set()
        for i, j in seed:                                       # a sample with two pairs sharing a row/column keeps the first
            if i not in rows and j not in cols:
                chosen.append((i, j))
                rows.add(i)
                cols.add(j)
        rest = sorted(((float(M2[i, j]), i, j) for i, j in pairs if i not in rows and j not in cols))
        for _, i, j in rest:
            if i not in rows and j not in cols:
                chosen.append((i, j))
                rows.add(i)
                cols.add(j)
        s = score(chosen)
        if best_score is None or s < best_score:
            best, best_score = chosen, s
    return sorted(best)


def _components(J: np.ndarray) -> List[Tuple[List[int], List[int]]]:
    """Connected components (rows, cols) of the bipartite compatibility graph, ignoring isolated nodes."""
    m, n = J.shape
    seen_r, seen_c = set(), set()
    comps = []
    for r0 in range(m):
        if r0 in seen_r or not J[r0].any():
            continue
        rows, cols, stack = [], [], [("r", r0)]
        seen_r.add(r0)
        while stack:
            kind, k = stack.pop()
            if kind == "r":
                rows.append(k)
                for c in np.nonzero(J[k])[0]:
                    if int(c) not in seen_c:
                        seen_c.add(int(c))
                        stack.append(("c", int(c)))
            else:
                cols.append(k)
                for r in np.nonzero(J[:, k])[0]:
                    if int(r) not in seen_r:
                        seen_r.add(int(r))
                        stack.append(("r", int(r)))
        comps.append((sorted(rows), sorted(cols)))
    return comps


class MLRansacTracker:
    """Multi-target constant-velocity tracker; call `step(t, detections)` once per measurement set."""

    def __init__(self, params: Optional[TrackerParams] = None):
        self.params = params or TrackerParams()
        self.rng = np.random.default_rng(self.params.seed)
        self.tracks: List[Track] = []
        self._next_id = 1
        self._t = None

    def step(self, t: float, detections: Sequence[Detection]) -> Tuple[List[Track], List[int]]:
        """Process the detections of time t.

        Returns (tracks, assignment): the live tracks (objects owned by the tracker, treat them as read-only) and,
        for every detection, the id of the track it ended up in (an updated one or a newly created one).
        """
        p = self.params
        if self._t is not None and t < self._t:
            raise ValueError(f"time went backwards: {t} < {self._t}")
        self._t = t
        z = np.array([np.asarray(d.z, dtype=float).reshape(2) for d in detections]).reshape(-1, 2)
        R = np.array([np.asarray(d.R, dtype=float).reshape(2, 2) for d in detections]).reshape(-1, 2, 2)
        if not np.all(np.isfinite(z)) or not np.all(np.isfinite(R)):
            raise ValueError("detections must be finite")
        n = len(z)
        assignment: List[Optional[int]] = [None] * n

        # a track that has outlived its timeout must not claim detections again
        self.tracks = [tr for tr in self.tracks
                       if t - tr.last_update <= (p.max_coast if tr.confirmed else p.tentative_timeout)]
        for tr in self.tracks:
            self._predict(tr, t)

        m = len(self.tracks)
        # A confirmed track unseen for more than `lost_after` is "lost": its covariance has grown so much that its gate
        # covers clutter, which would keep it alive forever. It stops taking detections directly; if the object comes
        # back, a new track is confirmed from scratch and then re-identified with it (see `_reidentify`).
        free_t = [i for i, tr in enumerate(self.tracks) if not self._lost(tr, t)]
        free_d = list(range(n))
        if m and n:
            zp = np.array([tr.x[:2] for tr in self.tracks])
            Pp = np.array([tr.P[:2, :2] for tr in self.tracks])
            M2 = mahalanobis_matrix(zp, Pp, z, R)
            for k in range(p.gate_rounds):
                if not free_t or not free_d:
                    break
                gate = p.gate_chi2 * p.gate_growth ** k
                sub = M2[np.ix_(free_t, free_d)]
                J = sub < gate
                if k > 0:
                    # only confirmed tracks may use the enlarged gate: with it, unconfirmed tracks chain random
                    # clutter detections into false tracks (measured: ~15 confirmed false tracks vs ~0)
                    J &= np.array([self.tracks[i].confirmed for i in free_t])[:, None]
                pairs = []
                # (a) pairs that are the only compatibility of both their track and their detection
                single = J & (J.sum(axis=1, keepdims=True) == 1) & (J.sum(axis=0, keepdims=True) == 1)
                pairs += [(int(i), int(j)) for i, j in zip(*np.nonzero(single))]
                # (b) the remaining compatible sets are ambiguous: ML-RANSAC per connected component
                Jr = J & ~(single.any(axis=1, keepdims=True) | single.any(axis=0, keepdims=True))
                for rows, cols in _components(Jr):
                    sel = ransac_assign(sub[np.ix_(rows, cols)], Jr[np.ix_(rows, cols)], self.rng, p)
                    pairs += [(rows[i], cols[j]) for i, j in sel]
                for i, j in pairs:
                    ti, dj = free_t[i], free_d[j]
                    self._update(self.tracks[ti], z[dj], R[dj], t)
                    assignment[dj] = self.tracks[ti].id
                done_t = {free_t[i] for i, _ in pairs}
                done_d = {free_d[j] for _, j in pairs}
                free_t = [i for i in free_t if i not in done_t]
                free_d = [j for j in free_d if j not in done_d]

        for j in free_d:
            tr = self._new_track(t, z[j], R[j])
            self.tracks.append(tr)
            assignment[j] = tr.id

        if p.consecutive_confirm:                # confirmation needs `confirm_hits` detections in a row
            # a young track (fewer than `coast_min_hits` detections) is dropped at its first miss: chance chains of
            # clutter confirm for a moment and would otherwise coast on as confirmed false tracks
            self.tracks = [tr for tr in self.tracks
                           if tr.last_update == t or (tr.confirmed and tr.hits >= p.coast_min_hits)]
        self._reidentify(t, assignment)
        return list(self.tracks), assignment  # type: ignore[return-value]

    def _lost(self, tr: Track, t: float) -> bool:
        return tr.confirmed and t - tr.last_update > self.params.lost_after

    def _reidentify(self, t: float, assignment: List[Optional[int]]) -> None:
        """A track confirmed this step takes over the id of the lost track whose prediction explains its position.

        Needing `confirm_hits` consecutive detections first is what keeps isolated clutter from reviving a lost
        track. The newcomer's state replaces the old one (position well measured, velocity from its own hits).
        """
        p = self.params
        lost = [tr for tr in self.tracks if self._lost(tr, t)]
        fresh = [tr for tr in self.tracks if tr.confirmed and tr.hits == p.confirm_hits and tr.last_update == t
                 and not self._lost(tr, t)]
        for new in fresh:
            if not lost:
                break
            zp = np.array([tr.x[:2] for tr in lost])
            Pp = np.array([tr.P[:2, :2] for tr in lost])
            m2 = mahalanobis_matrix(zp, Pp, new.x[None, :2], new.P[None, :2, :2])[:, 0]
            k = int(np.argmin(m2))
            if m2[k] >= p.gate_chi2:
                continue
            old = lost.pop(k)
            old.x, old.P, old.t_state, old.last_update = new.x, new.P, new.t_state, new.last_update
            old.hits += new.hits
            self.tracks.remove(new)
            assignment[:] = [old.id if a == new.id else a for a in assignment]

    def _predict(self, tr: Track, t: float):
        dt = t - tr.t_state
        if dt <= 0.0:
            return
        f = transition(dt)
        tr.x = f @ tr.x
        tr.P = f @ tr.P @ f.T + process_noise(dt, self.params.accel_sigma)
        tr.t_state = t

    def _update(self, tr: Track, z: np.ndarray, R: np.ndarray, t: float):
        S = H @ tr.P @ H.T + R
        K = tr.P @ H.T @ np.linalg.inv(S)
        a = np.eye(4) - K @ H
        tr.x = tr.x + K @ (z - H @ tr.x)
        tr.P = a @ tr.P @ a.T + K @ R @ K.T                      # Joseph form keeps P symmetric positive definite
        tr.hits += 1
        tr.last_update = t
        if tr.hits >= self.params.confirm_hits:
            tr.confirmed = True

    def _new_track(self, t: float, z: np.ndarray, R: np.ndarray) -> Track:
        p = self.params
        P = np.zeros((4, 4))
        P[:2, :2] = R
        P[2, 2] = P[3, 3] = p.init_velocity_sigma ** 2
        tr = Track(id=self._next_id, x=np.array([z[0], z[1], 0.0, 0.0]), P=P, hits=1, created=t, last_update=t,
                   confirmed=p.confirm_hits <= 1, moving_speed=p.moving_speed,
                   moving_chi2=p.moving_chi2, t_state=t)
        self._next_id += 1
        return tr
