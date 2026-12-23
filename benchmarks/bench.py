"""Benchmark tables for spanbudget-lab.  Deterministic seeds throughout.

Run: python3 -m benchmarks.bench
"""

import random
import statistics
import time
from math import comb

from spanbudget.core import (
    Job, optimum, optimum_via_job_subsets, optimum_curve, greedy_slots,
    greedy_fill, greedy_plus_local, random_restart_local, unit_dp_optimum,
    lp_relaxation, random_instance, greedy_trap, premium_instance,
)


def mean_max_min(v):
    return f"{statistics.mean(v):.3f} / {max(v):.3f} / {min(v):.3f}"


def table1_curve():
    print("## 1. f(K) = OPT theo ngân sách K: tính lõm (concavity)")
    rng = random.Random(101)
    for pre, name in [(True, "preemptive"), (False, "nonpreemptive")]:
        bad = 0
        trials = 120
        for _ in range(trials):
            jobs = random_instance(rng, 10, 10)
            f = optimum_curve(jobs, 10, pre)
            if any(f[k + 1] - f[k] > f[k] - f[k - 1] for k in range(1, 10)):
                bad += 1
        print(f"{name}: đường f(K) không lõm ở {bad}/{trials} instance")
    jobs = [Job(0, 2, 2, 10), Job(0, 1, 1, 1), Job(1, 2, 1, 1)]
    print("ví dụ tối thiểu f = [0, 1, 12]: slot thứ hai đáng giá gấp 11 lần "
          "slot đầu (ngưỡng p=2)")


def table2_premium():
    print("\n## 2. Premium của preemption OPT_pre / OPT_nonpre")
    print("xây dựng tường minh (unit job slot chẵn + job cần K slot, gain K):")
    for K in range(2, 9):
        jobs, T = premium_instance(K)
        pre = optimum(jobs, T, K, True)[0]
        non = optimum(jobs, T, K, False)[0]
        print(f"  K={K}: pre={pre} nonpre={non} tỉ lệ={pre/non:.3f}")
    rng = random.Random(102)
    for slack_max in (0, 2, 6):
        ratios = []
        for _ in range(50):
            jobs = random_instance(rng, 12, 12, slack_max=slack_max)
            non = optimum(jobs, 12, 5, False)[0]
            if non:
                ratios.append(optimum(jobs, 12, 5, True)[0] / non)
        print(f"ngẫu nhiên T=12 K=5 slack<={slack_max}: "
              f"TB/max/min = {mean_max_min(ratios)}")


def table3_greedy_family():
    print("\n## 3. Họ greedy so OPT (preemptive, T=12 K=5, 40 instance/ô)")
    rng = random.Random(103)
    for slack_max in (0, 2, 6):
        for pmin in (1, 2):
            rows = {k: [] for k in ("greedy", "fill", "g+local", "restart10")}
            for trial in range(40):
                jobs = random_instance(rng, 12, 12, slack_max=slack_max)
                if pmin == 2:
                    jobs = [Job(j.r, j.d, max(2, j.p), j.w)
                            if j.window >= 2 else j for j in jobs]
                op = optimum(jobs, 12, 5, True)[0]
                if not op:
                    continue
                rows["greedy"].append(greedy_slots(jobs, 12, 5, True)[0] / op)
                rows["fill"].append(greedy_fill(jobs, 12, 5, True)[0] / op)
                rows["g+local"].append(
                    greedy_plus_local(jobs, 12, 5, True)[0] / op)
                rows["restart10"].append(
                    random_restart_local(jobs, 12, 5, True, 10, trial)[0] / op)
            cells = "  ".join(
                f"{k} TB={statistics.mean(v):.3f} min={min(v):.3f}"
                for k, v in rows.items())
            print(f"slack<={slack_max} p>={pmin}: {cells}")


def table4_trap():
    print("\n## 4. Bẫy greedy: một job cần đủ K slot, gain M")
    for K in (2, 3, 4, 5):
        for big in (10, 100, 1000):
            jobs, T = greedy_trap(K, big)
            op = optimum(jobs, T, K, True)[0]
            g = greedy_slots(jobs, T, K, True)[0]
            gl = greedy_plus_local(jobs, T, K, True)[0]
            rr = random_restart_local(jobs, T, K, True, 20, 7)[0]
            print(f"K={K} M={big}: OPT={op} greedy={g} greedy+local={gl} "
                  f"restart20={rr} OPT/greedy={op/g:.1f}")


def table5_lp_weak_strong():
    print("\n## 5. LP yếu (trả tiền job p>K không thể xếp) so LP tăng cường")
    for m in (1, 5, 20, 100):
        jobs = [Job(0, 5, 5, 1)] * m + [Job(0, 1, 1, 1)]
        weak = lp_relaxation(jobs, 5, 4, strengthen=False)[0]
        strong = lp_relaxation(jobs, 5, 4)[0]
        print(f"  m={m} job bất khả thi: LP yếu={weak} ({float(weak):.1f}) "
              f"LP tăng cường={strong} OPT=1")
    rng = random.Random(105)
    for T, K, n, lmax in [(8, 4, 14, 5), (10, 5, 16, 6), (12, 6, 18, 7)]:
        weak_r, strong_r = [], []
        for _ in range(80):
            jobs = []
            for _ in range(n):
                length = rng.randint(2, lmax)
                r = rng.randint(0, T - length)
                jobs.append(Job(r, r + length, length, rng.randint(1, 5)))
            op = optimum(jobs, T, K, True)[0]
            if not op:
                continue
            weak_r.append(float(lp_relaxation(
                jobs, T, K, strengthen=False)[0]) / op)
            strong_r.append(float(lp_relaxation(jobs, T, K)[0]) / op)
        print(f"tight ngẫu nhiên T={T} K={K}: gap yếu TB={statistics.mean(weak_r):.3f} "
              f"max={max(weak_r):.3f}; tăng cường TB={statistics.mean(strong_r):.3f} "
              f"max={max(strong_r):.3f}")


def table6_lp_by_slack():
    print("\n## 6. Gap LP tăng cường theo slack (T=12 K=5, 50 instance/ô)")
    rng = random.Random(106)
    for slack_max in (0, 2, 6):
        r_pre, r_non = [], []
        for _ in range(50):
            jobs = random_instance(rng, 12, 12, slack_max=slack_max)
            lp = float(lp_relaxation(jobs, 12, 5)[0])
            op = optimum(jobs, 12, 5, True)[0]
            on = optimum(jobs, 12, 5, False)[0]
            if op:
                r_pre.append(lp / op)
            if on:
                r_non.append(lp / on)
        print(f"slack<={slack_max}: LP/OPT_pre TB/max = "
              f"{statistics.mean(r_pre):.3f}/{max(r_pre):.3f}; "
              f"LP/OPT_nonpre TB/max = "
              f"{statistics.mean(r_non):.3f}/{max(r_non):.3f}")


def table7_unit_dp():
    print("\n## 7. Trường hợp p=1: DP khoảng chính xác so greedy")
    rng = random.Random(107)
    bad, worst = 0, 1.0
    for _ in range(100):
        jobs = random_instance(rng, 12, 14, p_max=1)
        op = unit_dp_optimum(jobs, 12, 4)
        g = greedy_slots(jobs, 12, 4, True)[0]
        if op:
            worst = min(worst, g / op)
            bad += g < op
    print(f"greedy dưới tối ưu ở {bad}/100 instance, tỉ lệ xấu nhất {worst:.3f}")
    for T, n, K in [(60, 200, 15), (120, 300, 30)]:
        jobs = random_instance(rng, T, n, p_max=1, slack_max=20)
        t0 = time.time()
        val = unit_dp_optimum(jobs, T, K)
        print(f"DP T={T} n={n} K={K}: OPT={val} trong {time.time()-t0:.2f}s "
              f"(liệt kê C({T},{K}) bất khả thi)")


def table8_scaling():
    print("\n## 8. Quy mô liệt kê chính xác")
    rng = random.Random(108)
    for T in (10, 12, 14, 16, 18):
        K = T // 2
        jobs = random_instance(rng, T, 16)
        t0 = time.time()
        optimum(jobs, T, K, True)
        print(f"liệt kê active set T={T} K={K}: C(T,K)={comb(T, K)} "
              f"trong {time.time()-t0:.2f}s")
    for n in (8, 10, 12):
        jobs = random_instance(rng, 10, n)
        t0 = time.time()
        optimum_via_job_subsets(jobs, 10, 5, True)
        print(f"oracle tập con job n={n}: 2^n={1 << n} tập con, "
              f"mỗi tập con một bài toán min-span, {time.time()-t0:.2f}s")


if __name__ == "__main__":
    t0 = time.time()
    for fn in (table1_curve, table2_premium, table3_greedy_family,
               table4_trap, table5_lp_weak_strong, table6_lp_by_slack,
               table7_unit_dp, table8_scaling):
        fn()
    print(f"\ntổng thời gian benchmark: {time.time()-t0:.1f}s")
