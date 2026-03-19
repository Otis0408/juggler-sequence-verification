#!/usr/bin/env python3
"""
Supplementary Analysis for Juggler Sequence Research
=====================================================
Task 1: Random baseline comparison (Peak Position Ratio)
Task 2: Low R² vs High R² lambda distribution comparison
Task 3: Cross-validation with Top 10 starting values
"""

import json
import random
import statistics
import time
import sys
from collections import defaultdict

import gmpy2
from gmpy2 import mpz, isqrt
from scipy import stats
import numpy as np

# ─────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────
DATA_PATH = "/Users/otis/Desktop/数学研究项目/juggler/results/verification_100000000.json"
OUTPUT_PATH = "/Users/otis/Desktop/数学研究项目/juggler/results/supplementary_analysis.txt"

print("Loading verification data...")
with open(DATA_PATH) as f:
    data = json.load(f)
extreme_cases = data["extreme_cases"]
print(f"  Loaded {len(extreme_cases)} extreme cases.")

output_lines = []

def out(s=""):
    """Print and record a line."""
    print(s)
    output_lines.append(s)

# ═════════════════════════════════════════════════════════════
# TASK 1: Random Baseline Comparison (Peak Position Ratio)
# ═════════════════════════════════════════════════════════════
out("=" * 72)
out("TASK 1: Random Baseline Comparison — Peak Position Ratio (s*/L)")
out("=" * 72)
out()

# --- 1a. Juggler actual s*/L from extreme_cases ---
# Only use cases that reached 1 (completed sequences) for meaningful ratio
juggler_ratios = []
for case in extreme_cases:
    if case.get("reached_1", True) and case["steps"] > 0:
        ratio = case["peak_step"] / case["steps"]
        juggler_ratios.append(ratio)

out(f"Juggler actual sequences (reached_1=True): {len(juggler_ratios)}")

# --- 1b. Generate 10000 random "Juggler-like" sequences ---
random.seed(42)
N_RANDOM = 10000
random_ratios = []

for _ in range(N_RANDOM):
    d = random.randint(5, 8)  # starting digit count
    steps = 0
    peak_d = d
    peak_step = 0
    while d >= 1:
        steps += 1
        if random.random() < 0.5:
            # "even step": halve digits
            d = max(1, d // 2)
        else:
            # "odd step": multiply digits by 1.5
            d = int(d * 1.5)
        if d > peak_d:
            peak_d = d
            peak_step = steps
        # Stop if digits drop below 1 or sequence is very long
        if d < 1 or steps > 5000:
            break
    if steps > 0:
        random_ratios.append(peak_step / steps)

out(f"Random Juggler-like sequences generated: {len(random_ratios)}")
out()

# --- 1c. Statistics ---
def describe(name, arr):
    arr = np.array(arr)
    out(f"  {name}:")
    out(f"    Count    = {len(arr)}")
    out(f"    Mean     = {np.mean(arr):.6f}")
    out(f"    Std      = {np.std(arr):.6f}")
    out(f"    Median   = {np.median(arr):.6f}")
    out(f"    Min      = {np.min(arr):.6f}")
    out(f"    Max      = {np.max(arr):.6f}")
    out(f"    Q25      = {np.percentile(arr, 25):.6f}")
    out(f"    Q75      = {np.percentile(arr, 75):.6f}")
    return arr

out("Distribution statistics:")
j_arr = describe("Juggler actual (s*/L)", juggler_ratios)
out()
r_arr = describe("Random model (s*/L)", random_ratios)
out()

# --- 1d. KS test ---
ks_stat, ks_pvalue = stats.ks_2samp(j_arr, r_arr)
out(f"Kolmogorov-Smirnov two-sample test:")
out(f"  KS statistic = {ks_stat:.6f}")
out(f"  p-value      = {ks_pvalue:.2e}")
if ks_pvalue < 0.001:
    out(f"  Conclusion: The two distributions are SIGNIFICANTLY different (p < 0.001).")
    out(f"  The Juggler s*/L pattern is NOT a random artifact.")
elif ks_pvalue < 0.05:
    out(f"  Conclusion: The two distributions are significantly different (p < 0.05).")
else:
    out(f"  Conclusion: No significant difference detected (p >= 0.05).")
out()

# Also do a Mann-Whitney U test for robustness
u_stat, u_pvalue = stats.mannwhitneyu(j_arr, r_arr, alternative='two-sided')
out(f"Mann-Whitney U test (robustness check):")
out(f"  U statistic  = {u_stat:.1f}")
out(f"  p-value      = {u_pvalue:.2e}")
out()

# ═════════════════════════════════════════════════════════════
# TASK 2: Low vs High Peak Ratio — Lambda Distribution
# ═════════════════════════════════════════════════════════════
out("=" * 72)
out("TASK 2: Low vs High Peak Ratio Groups (threshold = 0.35)")
out("=" * 72)
out()

low_group = []   # peak_ratio < 0.35
high_group = []  # peak_ratio >= 0.35

for case in extreme_cases:
    steps = case["steps"]
    if steps == 0:
        continue
    ratio = case["peak_step"] / steps
    entry = {
        "n": case["n"],
        "steps": steps,
        "max_digits": case["max_digits"],
        "peak_step": case["peak_step"],
        "peak_ratio": ratio,
        "reached_1": case.get("reached_1", True),
    }
    if ratio < 0.35:
        low_group.append(entry)
    else:
        high_group.append(entry)

out(f"Total extreme cases: {len(extreme_cases)}")
out(f"Low ratio group  (peak_ratio < 0.35):  {len(low_group)}")
out(f"High ratio group (peak_ratio >= 0.35): {len(high_group)}")
out()

def group_stats(name, group):
    out(f"  --- {name} ---")
    out(f"    Count:              {len(group)}")
    if not group:
        out("    (empty group)")
        return
    steps_arr = [g["steps"] for g in group]
    digits_arr = [g["max_digits"] for g in group]
    ratio_arr = [g["peak_ratio"] for g in group]
    reached = sum(1 for g in group if g["reached_1"])

    out(f"    Reached 1:          {reached}/{len(group)} ({100*reached/len(group):.1f}%)")
    out(f"    Avg steps:          {np.mean(steps_arr):.2f}")
    out(f"    Median steps:       {np.median(steps_arr):.1f}")
    out(f"    Std steps:          {np.std(steps_arr):.2f}")
    out(f"    Avg peak digits:    {np.mean(digits_arr):.1f}")
    out(f"    Median peak digits: {np.median(digits_arr):.1f}")
    out(f"    Std peak digits:    {np.std(digits_arr):.1f}")
    out(f"    Peak ratio mean:    {np.mean(ratio_arr):.6f}")
    out(f"    Peak ratio median:  {np.median(ratio_arr):.6f}")
    out(f"    Peak ratio std:     {np.std(ratio_arr):.6f}")
    out(f"    Peak ratio min:     {np.min(ratio_arr):.6f}")
    out(f"    Peak ratio max:     {np.max(ratio_arr):.6f}")
    out(f"    Peak ratio Q25:     {np.percentile(ratio_arr, 25):.6f}")
    out(f"    Peak ratio Q75:     {np.percentile(ratio_arr, 75):.6f}")

group_stats("Low Ratio Group (< 0.35)", low_group)
out()
group_stats("High Ratio Group (>= 0.35)", high_group)
out()

# Distribution comparison between groups
if low_group and high_group:
    low_ratios = [g["peak_ratio"] for g in low_group]
    high_ratios = [g["peak_ratio"] for g in high_group]

    # Compare steps distributions
    low_steps = [g["steps"] for g in low_group]
    high_steps = [g["steps"] for g in high_group]
    ks2, p2 = stats.ks_2samp(low_steps, high_steps)
    out(f"KS test on steps between groups: stat={ks2:.4f}, p={p2:.2e}")

    # Compare peak digit distributions
    low_digits = [g["max_digits"] for g in low_group]
    high_digits = [g["max_digits"] for g in high_group]
    ks3, p3 = stats.ks_2samp(low_digits, high_digits)
    out(f"KS test on peak_digits between groups: stat={ks3:.4f}, p={p3:.2e}")
    out()

# ═════════════════════════════════════════════════════════════
# TASK 3: Cross-Validation Top 10 (two gmpy2 methods)
# ═════════════════════════════════════════════════════════════
out("=" * 72)
out("TASK 3: Cross-Validation — Top 10 Starting Values (gmpy2)")
out("=" * 72)
out()

TOP10 = [
    92502777, 56261531, 7110201, 13184021, 79843861,
    62185425, 63747389, 92945875, 55905923, 13782577,
]


def juggler_method1(n, max_steps=500):
    """Method 1: isqrt(n**3) for odd step."""
    n = mpz(n)
    steps = 0
    max_digits = len(str(n))
    peak_step = 0
    while n != 1 and steps < max_steps:
        steps += 1
        if n % 2 == 0:
            n = isqrt(n)
        else:
            n = isqrt(n ** 3)
        d = len(str(n))
        if d > max_digits:
            max_digits = d
            peak_step = steps
    reached_1 = (n == 1)
    return steps, max_digits, peak_step, reached_1


def juggler_method2(n, max_steps=500):
    """Method 2: isqrt(mpz(n)*mpz(n)*mpz(n)) for odd step."""
    n = mpz(n)
    steps = 0
    max_digits = len(str(n))
    peak_step = 0
    while n != 1 and steps < max_steps:
        steps += 1
        if n % 2 == 0:
            n = isqrt(n)
        else:
            n = isqrt(n * n * n)
        d = len(str(n))
        if d > max_digits:
            max_digits = d
            peak_step = steps
    reached_1 = (n == 1)
    return steps, max_digits, peak_step, reached_1


out(f"{'n':>12s} | {'Steps1':>6s} {'Peak1':>12s} {'PS1':>5s} {'R1':>5s} | "
    f"{'Steps2':>6s} {'Peak2':>12s} {'PS2':>5s} {'R2':>5s} | {'Match':>5s} | Time(s)")
out("-" * 105)

all_match = True
for n_val in TOP10:
    sys.stdout.write(f"  Computing n={n_val}...")
    sys.stdout.flush()
    t0 = time.time()

    s1, d1, p1, r1 = juggler_method1(n_val)
    t1 = time.time()
    s2, d2, p2, r2 = juggler_method2(n_val)
    t2 = time.time()

    match = (s1 == s2) and (d1 == d2) and (p1 == p2) and (r1 == r2)
    if not match:
        all_match = False

    elapsed = t2 - t0
    line = (f"{n_val:>12d} | {s1:>6d} {d1:>12d} {p1:>5d} {'Y' if r1 else 'N':>5s} | "
            f"{s2:>6d} {d2:>12d} {p2:>5d} {'Y' if r2 else 'N':>5s} | "
            f"{'YES' if match else 'NO':>5s} | {elapsed:.2f}")
    out(line)
    print(f" done ({elapsed:.1f}s)")

out()
out(f"All 10 cases consistent between Method 1 and Method 2: {'YES' if all_match else 'NO'}")
out()
out("Method 1: isqrt(n**3)")
out("Method 2: isqrt(mpz(n) * mpz(n) * mpz(n))")
out("Steps = total steps; Peak = max intermediate digit count; PS = peak step; R = reached 1")
out()

# ═════════════════════════════════════════════════════════════
# Save results
# ═════════════════════════════════════════════════════════════
out("=" * 72)
out("Analysis complete.")
out("=" * 72)

with open(OUTPUT_PATH, "w") as f:
    f.write("\n".join(output_lines) + "\n")

print(f"\nResults saved to: {OUTPUT_PATH}")
