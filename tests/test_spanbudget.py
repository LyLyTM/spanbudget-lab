import random
import unittest
from fractions import Fraction

from spanbudget.core import (
    Job, gain_of, schedulable, optimum, optimum_via_job_subsets, min_span,
    optimum_curve, greedy_slots, greedy_fill, local_search,
    greedy_plus_local, random_restart_local, unit_dp_optimum,
    lp_relaxation, random_instance, greedy_trap, premium_instance,
    lp_gap_instance,
)


class TestModel(unittest.TestCase):
    def test_schedulable_preemptive_scattered(self):
        j = Job(0, 6, 3, 5)
        self.assertTrue(schedulable(j, {0, 2, 4}, True))
        self.assertFalse(schedulable(j, {0, 2}, True))

    def test_schedulable_nonpreemptive_needs_run(self):
        j = Job(0, 6, 3, 5)
        self.assertFalse(schedulable(j, {0, 2, 4}, False))
        self.assertTrue(schedulable(j, {2, 3, 4}, False))
        self.assertFalse(schedulable(j, {1, 2, 4, 5}, False))

    def test_window_bounds(self):
        j = Job(2, 5, 2, 7)
        self.assertFalse(schedulable(j, {0, 1}, True))
        self.assertTrue(schedulable(j, {3, 4}, False))
        self.assertEqual(j.slack, 1)

    def test_invalid_job(self):
        with self.assertRaises(ValueError):
            Job(3, 3, 1, 1)
        with self.assertRaises(ValueError):
            Job(0, 3, 0, 1)

    def test_gain_of(self):
        jobs = [Job(0, 2, 2, 3), Job(0, 1, 1, 4)]
        self.assertEqual(gain_of(jobs, {0, 1}, True), 7)
        self.assertEqual(gain_of(jobs, {1}, True), 0)


class TestOptimumOracles(unittest.TestCase):
    def test_optimum_matches_job_subset_oracle(self):
        rng = random.Random(11)
        for _ in range(25):
            T = rng.randint(4, 9)
            jobs = random_instance(rng, T, rng.randint(1, 7))
            for pre in (True, False):
                for K in range(T + 1):
                    self.assertEqual(
                        optimum(jobs, T, K, pre)[0],
                        optimum_via_job_subsets(jobs, T, K, pre))

    def test_preemptive_dominates(self):
        rng = random.Random(12)
        for _ in range(40):
            T = 11
            jobs = random_instance(rng, T, 10)
            for K in range(T + 1):
                self.assertGreaterEqual(optimum(jobs, T, K, True)[0],
                                        optimum(jobs, T, K, False)[0])

    def test_tight_jobs_variants_coincide(self):
        rng = random.Random(13)
        for _ in range(30):
            T = 10
            jobs = random_instance(rng, T, 9, slack_max=0)
            for K in range(T + 1):
                self.assertEqual(optimum(jobs, T, K, True)[0],
                                 optimum(jobs, T, K, False)[0])

    def test_min_span(self):
        jobs = [Job(0, 4, 2, 1), Job(2, 6, 2, 1)]
        self.assertEqual(min_span(jobs, 6, True), 2)   # slots {2,3} serve both
        self.assertEqual(min_span(jobs, 6, False), 2)
        self.assertIsNone(min_span([Job(0, 2, 3, 1)], 4, True))

    def test_curve_not_concave_example(self):
        jobs = [Job(0, 2, 2, 10), Job(0, 1, 1, 1), Job(1, 2, 1, 1)]
        self.assertEqual(optimum_curve(jobs, 2, True), [0, 1, 12])

    def test_curve_monotone_and_saturates(self):
        rng = random.Random(14)
        jobs = random_instance(rng, 9, 8)
        f = optimum_curve(jobs, 9, True)
        self.assertTrue(all(a <= b for a, b in zip(f, f[1:])))
        self.assertEqual(f[9], sum(j.w for j in jobs if j.p <= j.window))


class TestHeuristics(unittest.TestCase):
    def test_greedy_stops_at_zero_marginal(self):
        jobs = [Job(0, 4, 2, 10), Job(0, 4, 3, 10)]
        self.assertEqual(greedy_slots(jobs, 4, 3, True)[0], 0)
        self.assertGreater(greedy_fill(jobs, 4, 3, True)[0], 0)

    def test_greedy_trap_unbounded(self):
        for K, big in [(3, 10), (4, 100), (5, 1000)]:
            jobs, T = greedy_trap(K, big)
            for pre in (True, False):
                self.assertEqual(optimum(jobs, T, K, pre)[0], big + K)
                self.assertEqual(greedy_slots(jobs, T, K, pre)[0], 2 * K)
                self.assertEqual(greedy_fill(jobs, T, K, pre)[0], 2 * K)
                # 1-swap local search cannot cross the valley either
                self.assertEqual(greedy_plus_local(jobs, T, K, pre)[0], 2 * K)

    def test_local_search_never_worse_than_start(self):
        rng = random.Random(15)
        for _ in range(20):
            jobs = random_instance(rng, 10, 9)
            start = frozenset(rng.sample(range(10), 4))
            g0 = gain_of(jobs, start, True)
            g1, s1 = local_search(jobs, 10, 4, True, start)
            self.assertGreaterEqual(g1, g0)
            self.assertLessEqual(len(s1), 4)

    def test_random_restart_finds_trap_optimum_small_k(self):
        jobs, T = greedy_trap(2, 100)
        self.assertEqual(
            random_restart_local(jobs, T, 2, True, 20, 7)[0], 102)


class TestPremium(unittest.TestCase):
    def test_premium_construction(self):
        expected = {2: (4, 3), 3: (6, 5), 4: (8, 6), 5: (10, 8),
                    6: (12, 9), 7: (14, 11), 8: (16, 12)}
        for K, (pre, non) in expected.items():
            jobs, T = premium_instance(K)
            self.assertEqual(optimum(jobs, T, K, True)[0], pre)
            self.assertEqual(optimum(jobs, T, K, False)[0], non)


class TestUnitDP(unittest.TestCase):
    def test_unit_dp_matches_brute_force(self):
        rng = random.Random(16)
        for _ in range(30):
            T = rng.randint(3, 11)
            jobs = random_instance(rng, T, rng.randint(1, 13), p_max=1)
            for K in range(T + 1):
                self.assertEqual(unit_dp_optimum(jobs, T, K),
                                 optimum(jobs, T, K, True)[0])

    def test_unit_dp_rejects_long_jobs(self):
        with self.assertRaises(ValueError):
            unit_dp_optimum([Job(0, 3, 2, 1)], 3, 2)

    def test_unit_greedy_can_be_suboptimal(self):
        # coverage greedy is not exact even when every p == 1
        jobs = [Job(0, 2, 1, 3), Job(1, 3, 1, 3), Job(0, 1, 1, 2),
                Job(2, 3, 1, 2)]
        self.assertEqual(unit_dp_optimum(jobs, 3, 2), 10)
        self.assertLess(greedy_slots(jobs, 3, 2, True)[0], 10)


class TestLP(unittest.TestCase):
    def test_lp_gap_example_exact(self):
        jobs, T, K = lp_gap_instance()
        value, x, y = lp_relaxation(jobs, T, K)
        self.assertEqual(value, Fraction(3, 2))
        self.assertEqual(optimum(jobs, T, K, True)[0], 1)
        # the LP optimum is not unique: (1/2, 1, 1/2) with y = (3/4, 3/4)
        # and the vertex (1, 1, 0) with y = (1, 1/2) are both optimal
        self.assertLessEqual(sum(x), K)
        self.assertEqual(sum(y), Fraction(3, 2))

    def test_lp_upper_bounds_both_variants(self):
        rng = random.Random(17)
        for _ in range(30):
            T, K = 10, 4
            jobs = random_instance(rng, T, 10)
            value, _, _ = lp_relaxation(jobs, T, K)
            self.assertGreaterEqual(value, optimum(jobs, T, K, True)[0])
            self.assertGreaterEqual(value, optimum(jobs, T, K, False)[0])

    def test_weak_lp_pays_impossible_jobs(self):
        for m, weak in [(1, Fraction(9, 5)), (5, Fraction(5)),
                        (20, Fraction(17)), (100, Fraction(81))]:
            jobs = [Job(0, 5, 5, 1)] * m + [Job(0, 1, 1, 1)]
            self.assertEqual(
                lp_relaxation(jobs, 5, 4, strengthen=False)[0], weak)
            self.assertEqual(lp_relaxation(jobs, 5, 4)[0], 1)
            self.assertEqual(optimum(jobs, 5, 4, True)[0], 1)


if __name__ == "__main__":
    unittest.main()
