"""Throughput with a span budget: exact small-scale reconstruction.

Model (reconstructed from the abstract of arXiv:2612.36657 only):
time is split into unit slots 0..T-1.  A machine processing an unlimited
number of jobs in parallel may be switched on for at most K slots (the
span budget).  Each job has a release slot r, a deadline d (it may use
slots r..d-1), a processing time p and a gain w.  A job earns its gain
iff it can be scheduled inside the chosen active set S, |S| <= K:

* preemptive variant: |S intersect [r, d)| >= p;
* nonpreemptive variant: [r, d) contains a run of p consecutive active
  slots.

Everything here is exact: optima by enumerating active sets, cross-checked
by an independent job-subset / minimum-span oracle, the fractional
relaxation by a Fraction simplex with a two-sided feasibility certificate,
and the unit-processing special case by an interval DP.
"""

from fractions import Fraction
from itertools import combinations
import random


class Job:
    __slots__ = ("r", "d", "p", "w")

    def __init__(self, r, d, p, w):
        if not (0 <= r < d):
            raise ValueError("need 0 <= r < d")
        if p < 1:
            raise ValueError("need p >= 1")
        if w < 0:
            raise ValueError("need w >= 0")
        self.r, self.d, self.p, self.w = r, d, p, w

    @property
    def window(self):
        return self.d - self.r

    @property
    def slack(self):
        return self.window - self.p

    def __repr__(self):
        return f"Job(r={self.r}, d={self.d}, p={self.p}, w={self.w})"


def schedulable(job, active, preemptive):
    """active: frozenset/set of slots.  Exact predicate, both variants."""
    if preemptive:
        return sum(1 for t in range(job.r, job.d) if t in active) >= job.p
    run = 0
    for t in range(job.r, job.d):
        run = run + 1 if t in active else 0
        if run >= job.p:
            return True
    return False


def gain_of(jobs, active, preemptive):
    return sum(j.w for j in jobs if schedulable(j, active, preemptive))


def optimum(jobs, T, K, preemptive):
    """Exact optimum by enumerating active sets of size <= K.

    Returns (best_gain, best_active_frozenset).  Ties keep the smallest
    active set, then the lexicographically first.
    """
    if K < 0 or T < 0:
        raise ValueError("need T, K >= 0")
    K = min(K, T)
    best_gain, best_set = -1, frozenset()
    for size in range(K + 1):
        for combo in combinations(range(T), size):
            active = frozenset(combo)
            g = gain_of(jobs, active, preemptive)
            if g > best_gain:
                best_gain, best_set = g, active
    return best_gain, best_set


def min_span(jobs_subset, T, preemptive):
    """Minimum |S| making every job in the subset schedulable (or None)."""
    for size in range(T + 1):
        for combo in combinations(range(T), size):
            active = frozenset(combo)
            if all(schedulable(j, active, preemptive) for j in jobs_subset):
                return size
    return None


def optimum_via_job_subsets(jobs, T, K, preemptive):
    """Independent oracle: max gain subset whose minimum span is <= K."""
    best = 0
    n = len(jobs)
    for mask in range(1 << n):
        subset = [jobs[i] for i in range(n) if mask >> i & 1]
        g = sum(j.w for j in subset)
        if g <= best:
            continue
        span = min_span(subset, T, preemptive)
        if span is not None and span <= K:
            best = g
    return best


def optimum_curve(jobs, T, preemptive):
    """f(K) for K = 0..T, exact."""
    return [optimum(jobs, T, K, preemptive)[0] for K in range(T + 1)]


# ---------------------------------------------------------------- heuristics

def greedy_slots(jobs, T, K, preemptive):
    """Add the slot with the largest immediate marginal gain, K times."""
    active = set()
    cur = gain_of(jobs, active, preemptive)
    for _ in range(min(K, T)):
        best_t, best_g = None, cur
        for t in range(T):
            if t in active:
                continue
            g = gain_of(jobs, active | {t}, preemptive)
            if g > best_g:
                best_t, best_g = t, g
        if best_t is None:
            break
        active.add(best_t)
        cur = best_g
    return cur, frozenset(active)


def greedy_fill(jobs, T, K, preemptive):
    """Greedy that always spends the whole budget: add the slot with the
    largest marginal gain even when every marginal gain is still zero
    (ties: smallest slot).  Plain greedy_slots stops at the first
    all-zero round, which is immediate when every job needs p >= 2."""
    active = set()
    for _ in range(min(K, T)):
        best_t, best_g = None, None
        for t in range(T):
            if t in active:
                continue
            g = gain_of(jobs, active | {t}, preemptive)
            if best_g is None or g > best_g:
                best_t, best_g = t, g
        active.add(best_t)
    return gain_of(jobs, active, preemptive), frozenset(active)


def local_search(jobs, T, K, preemptive, start):
    """1-swap / add / drop hill climbing from a starting active set."""
    active = set(start)
    cur = gain_of(jobs, active, preemptive)
    improved = True
    while improved:
        improved = False
        moves = []
        if len(active) < min(K, T):
            moves += [active | {t} for t in range(T) if t not in active]
        moves += [active - {t} for t in active]
        moves += [(active - {a}) | {b}
                  for a in active for b in range(T) if b not in active]
        for cand in moves:
            g = gain_of(jobs, cand, preemptive)
            if g > cur:
                active, cur, improved = set(cand), g, True
                break
    return cur, frozenset(active)


def greedy_plus_local(jobs, T, K, preemptive):
    g, s = greedy_slots(jobs, T, K, preemptive)
    return local_search(jobs, T, K, preemptive, s)


def random_restart_local(jobs, T, K, preemptive, restarts, seed):
    rng = random.Random(seed)
    best_g, best_s = greedy_plus_local(jobs, T, K, preemptive)
    for _ in range(restarts):
        start = frozenset(rng.sample(range(T), min(K, T))) if T else frozenset()
        g, s = local_search(jobs, T, K, preemptive, start)
        if g > best_g:
            best_g, best_s = g, s
    return best_g, best_s


# ------------------------------------------------------- unit-processing DP

def unit_dp_optimum(jobs, T, K):
    """Exact optimum when every p == 1 (both variants coincide).

    DP over the last chosen slot: choosing slot t after slot s newly
    covers exactly the jobs with r > s and r <= t < d (a job with
    r <= s < t < d already contains s, since its window is an interval).
    """
    if any(j.p != 1 for j in jobs):
        raise ValueError("unit DP needs every p == 1")
    K = min(K, T)
    # newly[t][s + 1]: gain first covered by slot t after previous slot s
    newly = [[sum(j.w for j in jobs if s - 1 < j.r <= t < j.d)
              for s in range(T + 1)] for t in range(T)]
    NEG = -10 ** 18
    # dp[k][t]: best gain using k slots, last chosen slot t
    dp = [[NEG] * T for _ in range(K + 1)]
    for t in range(T):
        if K >= 1:
            dp[1][t] = newly[t][0]
    for k in range(2, K + 1):
        for t in range(T):
            dp[k][t] = max((dp[k - 1][s] + newly[t][s + 1]
                            for s in range(t)), default=NEG)
    return max([0] + [dp[k][t] for k in range(1, K + 1) for t in range(T)])


# --------------------------------------------------------- LP relaxation

def _simplex_max(c, A, b):
    """max c.x s.t. A x <= b, x >= 0, exact Fraction, Bland's rule.

    Assumes b >= 0 (origin feasible).  Returns (value, x list).
    """
    m, n = len(A), len(c)
    # tableau rows: constraints + objective; columns: x, slacks, rhs
    tab = []
    for i in range(m):
        row = [Fraction(A[i][j]) for j in range(n)]
        row += [Fraction(1) if j == i else Fraction(0) for j in range(m)]
        row.append(Fraction(b[i]))
        tab.append(row)
    obj = [Fraction(-c[j]) for j in range(n)] + [Fraction(0)] * m + [Fraction(0)]
    basis = [n + i for i in range(m)]
    width = n + m
    while True:
        enter = next((j for j in range(width) if obj[j] < 0), None)
        if enter is None:
            break
        leave, best_ratio = None, None
        for i in range(m):
            if tab[i][enter] > 0:
                ratio = tab[i][width] / tab[i][enter]
                if (best_ratio is None or ratio < best_ratio
                        or (ratio == best_ratio and basis[i] < basis[leave])):
                    leave, best_ratio = i, ratio
        if leave is None:
            raise ValueError("LP unbounded")
        piv = tab[leave][enter]
        tab[leave] = [v / piv for v in tab[leave]]
        for i in range(m):
            if i != leave and tab[i][enter] != 0:
                f = tab[i][enter]
                tab[i] = [a - f * bb for a, bb in zip(tab[i], tab[leave])]
        if obj[enter] != 0:
            f = obj[enter]
            obj = [a - f * bb for a, bb in zip(obj, tab[leave])]
        basis[leave] = enter
    x = [Fraction(0)] * n
    for i in range(m):
        if basis[i] < n:
            x[basis[i]] = tab[i][width]
    return obj[width], x


def lp_relaxation(jobs, T, K, strengthen=True):
    """Fractional relaxation, valid for both variants:

        max sum_j w_j y_j
        s.t. sum_t x_t <= K, 0 <= x_t <= 1,
             p_j y_j <= sum_{t in [r_j, d_j)} x_t, 0 <= y_j <= 1.

    With strengthen=True (default) jobs with p_j > K get y_j = 0: they
    can never be scheduled, yet the weak relaxation pays them up to
    K/p_j of their gain, so its gap is unbounded in the number of such
    jobs.  Solved exactly; the returned (value, x, y) is verified
    feasible and the value is checked against the objective.
    """
    if strengthen:
        kept = [j for j in jobs if j.p <= K]
        value, x, y_kept = lp_relaxation(kept, T, K, strengthen=False)
        y, it = [], iter(y_kept)
        for j in jobs:
            y.append(next(it) if j.p <= K else Fraction(0))
        return value, x, y
    n = len(jobs)
    # variables: x_0..x_{T-1}, y_0..y_{n-1}
    c = [0] * T + [j.w for j in jobs]
    A, b = [], []
    A.append([1] * T + [0] * n)
    b.append(K)
    for t in range(T):
        row = [0] * (T + n)
        row[t] = 1
        A.append(row)
        b.append(1)
    for idx, j in enumerate(jobs):
        row = [0] * (T + n)
        for t in range(j.r, j.d):
            row[t] = -1
        row[T + idx] = j.p
        A.append(row)
        b.append(0)
        row = [0] * (T + n)
        row[T + idx] = 1
        A.append(row)
        b.append(1)
    value, sol = _simplex_max(c, A, b)
    x, y = sol[:T], sol[T:]
    # certificate check
    assert all(v >= 0 for v in sol)
    assert sum(x) <= K
    assert all(v <= 1 for v in x) and all(v <= 1 for v in y)
    for idx, j in enumerate(jobs):
        assert j.p * y[idx] <= sum(x[t] for t in range(j.r, j.d))
    assert sum(j.w * y[i] for i, j in enumerate(jobs)) == value
    return value, x, y


# ------------------------------------------------------------- generators

def random_instance(rng, T, n, p_max=4, w_max=10, slack_max=6):
    jobs = []
    for _ in range(n):
        p = rng.randint(1, p_max)
        slack = rng.randint(0, slack_max)
        window = min(T, p + slack)
        r = rng.randint(0, T - window)
        jobs.append(Job(r, r + window, p, rng.randint(1, w_max)))
    return jobs


def greedy_trap(K, big_gain):
    """One job needing all K slots of [0, K); unit jobs pay 1 inside that
    window and 2 outside it (T = 2K).  Greedy never starts the big job."""
    jobs = [Job(0, K, K, big_gain)]
    jobs += [Job(t, t + 1, 1, 1) for t in range(K)]
    jobs += [Job(t, t + 1, 1, 2) for t in range(K, 2 * K)]
    return jobs, 2 * K


def premium_instance(K):
    """Unit jobs on even slots of [0, 2K) plus one job needing K slots
    anywhere in [0, 2K) with gain K.  Preemption collects everything;
    a contiguous block cannot."""
    jobs = [Job(2 * i, 2 * i + 1, 1, 1) for i in range(K)]
    jobs.append(Job(0, 2 * K, K, K))
    return jobs, 2 * K


def lp_gap_instance():
    """T=3, K=2: two tight length-2 jobs overlapping on the middle slot."""
    return [Job(0, 2, 2, 1), Job(1, 3, 2, 1)], 3, 2
