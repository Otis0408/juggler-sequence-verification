#!/usr/bin/env python3
"""
Reviewer Improvements Script
============================
Tasks:
  1. floor(sqrt(n)) parity verification for million-digit extreme cases
  2. Observation 1 intermediate sampling: D(N) power-law fit
  3. Low R² vs High R² trajectory decay comparison figure
  4. Summary output for paper
"""

import json
import os
import sys
import time
import math
from collections import defaultdict

import gmpy2
from gmpy2 import mpz, isqrt
import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Paths ──────────────────────────────────────────────────────────────
BASE      = "/Users/otis/Desktop/数学研究项目/juggler"
RES_DIR   = os.path.join(BASE, "results")
FIG_DIR   = os.path.join(BASE, "paper", "figures")
JSON_1E8  = os.path.join(RES_DIR, "verification_100000000.json")
JSON_1E7  = os.path.join(RES_DIR, "verification_10000000.json")
BENCH_1E5 = os.path.join(RES_DIR, "benchmark_100000.json")
OUT_TXT   = os.path.join(RES_DIR, "reviewer_improvements.txt")

os.makedirs(FIG_DIR, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────
print("Loading data …")
with open(JSON_1E8) as f:
    data_1e8 = json.load(f)
extreme_cases = data_1e8["extreme_cases"]
print(f"  extreme_cases (1e8): {len(extreme_cases)}")

with open(JSON_1E7) as f:
    data_1e7 = json.load(f)
extreme_1e7 = data_1e7["extreme_cases"]
print(f"  extreme_cases (1e7): {len(extreme_1e7)}")

results = {}   # will hold text blocks for each task

# ══════════════════════════════════════════════════════════════════════
#  TASK 1 : floor(sqrt(n)) parity for million-digit cases
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 1: floor(sqrt(n)) parity verification for million-digit cases")
print("="*70)

million_cases = [e for e in extreme_cases if e["max_digits"] > 1_000_000]
million_cases.sort(key=lambda e: -e["max_digits"])
print(f"  Cases with max_digits > 1,000,000: {len(million_cases)}")

def juggler_step(n_mpz):
    """One step of the juggler sequence using gmpy2.
    Even: floor(n^(1/2)) = isqrt(n)
    Odd:  floor(n^(3/2)) = isqrt(n^3)
    """
    if n_mpz % 2 == 0:
        return isqrt(n_mpz)
    else:
        return isqrt(n_mpz * n_mpz * n_mpz)  # isqrt(n^3) = floor(n^(3/2))

def count_consecutive_odd_steps(n_val, max_steps=200):
    """Count how many consecutive odd steps starting from n."""
    x = mpz(n_val)
    count = 0
    for _ in range(max_steps):
        if x % 2 == 0:
            break
        count += 1
        x = juggler_step(x)
    return count

# Analyse floor(sqrt(n)) parity for million-digit cases
sqrt_odd_count = 0
sqrt_even_count = 0
odd_step_counts = []

t0 = time.time()
for i, e in enumerate(million_cases):
    n = e["n"]
    s = isqrt(mpz(n))
    if s % 2 == 1:
        sqrt_odd_count += 1
    else:
        sqrt_even_count += 1
    # Count consecutive odd steps (fast – n is small, ~8 digits)
    odd_steps = count_consecutive_odd_steps(n)
    odd_step_counts.append(odd_steps)
    if (i + 1) % 50 == 0:
        print(f"    processed {i+1}/{len(million_cases)} …")

t1 = time.time()
total_m = len(million_cases)
pct_odd = sqrt_odd_count / total_m * 100

# Also compute for all 35,178 extreme cases
all_sqrt_odd = 0
for e in extreme_cases:
    s = isqrt(mpz(e["n"]))
    if s % 2 == 1:
        all_sqrt_odd += 1
all_pct_odd = all_sqrt_odd / len(extreme_cases) * 100

avg_odd_steps = np.mean(odd_step_counts)
max_odd_steps = max(odd_step_counts)
min_odd_steps = min(odd_step_counts)

task1_lines = []
task1_lines.append("TASK 1: floor(sqrt(n)) Parity Verification for Million-Digit Cases")
task1_lines.append("=" * 70)
task1_lines.append(f"")
task1_lines.append(f"Dataset: {total_m} extreme cases with max_digits > 1,000,000")
task1_lines.append(f"  (from {len(extreme_cases)} total extreme cases with max_digits > 10,000)")
task1_lines.append(f"")
task1_lines.append(f"floor(sqrt(n)) parity:")
task1_lines.append(f"  Odd:  {sqrt_odd_count:>6d}  ({pct_odd:.2f}%)")
task1_lines.append(f"  Even: {sqrt_even_count:>6d}  ({100-pct_odd:.2f}%)")
task1_lines.append(f"")
task1_lines.append(f"Comparison:")
task1_lines.append(f"  Million-digit cases:   {pct_odd:.2f}% have odd floor(sqrt(n))")
task1_lines.append(f"  All 35,178 extreme:    {all_pct_odd:.2f}% have odd floor(sqrt(n))")
task1_lines.append(f"  Random odd numbers:    50.00% expected")
task1_lines.append(f"")
task1_lines.append(f"Consecutive odd steps from n:")
task1_lines.append(f"  Mean:  {avg_odd_steps:.2f}")
task1_lines.append(f"  Min:   {min_odd_steps}")
task1_lines.append(f"  Max:   {max_odd_steps}")
task1_lines.append(f"  Median: {np.median(odd_step_counts):.0f}")

# Distribution of odd step counts
from collections import Counter
step_dist = Counter(odd_step_counts)
task1_lines.append(f"")
task1_lines.append(f"Distribution of consecutive odd steps:")
for k in sorted(step_dist.keys()):
    task1_lines.append(f"    {k} steps: {step_dist[k]:>4d} cases ({step_dist[k]/total_m*100:.1f}%)")

task1_lines.append(f"")
task1_lines.append(f"Computation time: {t1-t0:.1f}s")

task1_text = "\n".join(task1_lines)
print(task1_text)
results["task1"] = task1_text


# ══════════════════════════════════════════════════════════════════════
#  TASK 2 : D(N) intermediate sampling for Observation 1
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 2: D(N) intermediate sampling points")
print("="*70)

# Combine extreme_cases from 1e8 and 1e7 to cover all n values
# Also try to get small-n data from benchmark files
all_extreme = {}
# From 1e8 data
for e in extreme_cases:
    n = e["n"]
    if n not in all_extreme or e["max_digits"] > all_extreme[n]["max_digits"]:
        all_extreme[n] = e
# From 1e7 data (may have smaller n not in 1e8 due to threshold)
for e in extreme_1e7:
    n = e["n"]
    if n not in all_extreme or e["max_digits"] > all_extreme[n]["max_digits"]:
        all_extreme[n] = e

print(f"  Combined unique extreme cases: {len(all_extreme)}")

# Sort all extreme cases by n
sorted_extreme = sorted(all_extreme.items(), key=lambda x: x[0])

# Target N values
N_values = [
    50_000, 100_000, 200_000, 500_000,
    1_000_000, 2_000_000, 5_000_000,
    10_000_000, 20_000_000, 50_000_000, 100_000_000
]

# For small N, the extreme_cases may not have entries because max_digits
# thresholds filter them out. We need to compute D(N) for small N ourselves.
# Let's first check what's available.
print("  Checking coverage for small N values …")

# For N <= 100000, we may need to brute-force compute D(N)
# Let's check the smallest n in our extreme data
min_n_extreme = sorted_extreme[0][0] if sorted_extreme else float('inf')
print(f"  Smallest n in extreme data: {min_n_extreme}")

# Compute D(N) for each target
def compute_max_digits_up_to(limit):
    """Brute-force compute max max_digits for all odd n up to limit."""
    best_n = 0
    best_digits = 0
    for n in range(3, limit + 1, 2):  # only odd numbers are interesting
        x = mpz(n)
        local_max_digits = len(str(n))
        step = 0
        while x != 1 and step < 1000:
            x = juggler_step(x)
            d = x.num_digits()
            if d > local_max_digits:
                local_max_digits = d
            step += 1
        if local_max_digits > best_digits:
            best_digits = local_max_digits
            best_n = n
    return best_n, best_digits

# For small N, compute directly via brute-force sweep
small_threshold = 200_000  # compute brute-force up to this

print(f"  Computing D(N) for N <= {small_threshold} by brute force …")
t0 = time.time()

running_max_digits = 0
running_max_n = 0
dn_results = {}

current_target_idx = 0
sorted_targets = sorted(N_values)

for n in range(3, small_threshold + 1, 2):
    x = mpz(n)
    local_max = len(str(n))
    step = 0
    while x != 1 and step < 2000:
        x = juggler_step(x)
        d = int(x.num_digits())
        if d > local_max:
            local_max = d
        step += 1
    if local_max > running_max_digits:
        running_max_digits = local_max
        running_max_n = n

    while current_target_idx < len(sorted_targets) and n >= sorted_targets[current_target_idx] - 1:
        N = sorted_targets[current_target_idx]
        if n >= N - 1:  # we've reached or passed this target
            dn_results[N] = (running_max_n, running_max_digits)
            current_target_idx += 1
        else:
            break

t1 = time.time()
print(f"  Brute force done in {t1-t0:.1f}s")
print(f"  D(N) from brute force: {dn_results}")

# For larger N, use the extreme_cases data
# We need the running maximum of max_digits as n increases
# Sort extreme cases by n, then compute running max
for N in N_values:
    if N in dn_results:
        continue
    # Find max max_digits among all extreme cases with n <= N
    best_digits = 0
    best_n = 0
    for en, edata in sorted_extreme:
        if en > N:
            break
        if edata["max_digits"] > best_digits:
            best_digits = edata["max_digits"]
            best_n = en
    # Also consider brute force results for small n
    if N <= small_threshold:
        if small_threshold in dn_results:
            bf_n, bf_d = dn_results[small_threshold]
            if bf_d > best_digits:
                best_digits = bf_d
                best_n = bf_n
    else:
        # Incorporate brute force max
        bf_n, bf_d = dn_results.get(small_threshold, (0, 0))
        if bf_d > best_digits:
            best_digits = bf_d
            best_n = bf_n
    dn_results[N] = (best_n, best_digits)

print("\n  D(N) table:")
for N in sorted(N_values):
    rn, rd = dn_results[N]
    log_d = math.log10(rd) if rd > 0 else 0
    print(f"    N={N:>12,}  record_n={rn:>12,}  D(N)={rd:>12,}  log10(D(N))={log_d:.4f}")

# Power-law fit: D(N) ~ c * N^alpha
# log10(D(N)) = log10(c) + alpha * log10(N)
log_N = np.array([math.log10(N) for N in sorted(N_values)])
log_D = np.array([math.log10(dn_results[N][1]) if dn_results[N][1] > 0 else 0 for N in sorted(N_values)])

# Filter out zero entries
mask = log_D > 0
log_N_fit = log_N[mask]
log_D_fit = log_D[mask]

slope, intercept, r_value, p_value, std_err = stats.linregress(log_N_fit, log_D_fit)
alpha = slope
R2 = r_value ** 2
c = 10 ** intercept

task2_lines = []
task2_lines.append("TASK 2: D(N) Intermediate Sampling Points (Observation 1)")
task2_lines.append("=" * 70)
task2_lines.append("")
task2_lines.append(f"{'N':>14s}  {'record_n':>12s}  {'D(N)':>12s}  {'log10(D(N))':>12s}")
task2_lines.append("-" * 58)
for N in sorted(N_values):
    rn, rd = dn_results[N]
    log_d = math.log10(rd) if rd > 0 else 0
    task2_lines.append(f"{N:>14,}  {rn:>12,}  {rd:>12,}  {log_d:>12.4f}")
task2_lines.append("")
task2_lines.append(f"Power-law fit:  D(N) ~ {c:.4e} * N^{alpha:.4f}")
task2_lines.append(f"  alpha = {alpha:.4f} +/- {std_err:.4f}")
task2_lines.append(f"  R^2   = {R2:.6f}")
task2_lines.append(f"  p-value = {p_value:.2e}")
task2_lines.append("")
task2_lines.append(f"Interpretation: The exponent alpha ~ {alpha:.2f} suggests that")
task2_lines.append(f"  the maximum intermediate digit count grows roughly as N^{alpha:.2f}.")

task2_text = "\n".join(task2_lines)
print(task2_text)
results["task2"] = task2_text


# ══════════════════════════════════════════════════════════════════════
#  TASK 3 : Decay comparison figure (smooth vs staircase)
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 3: Post-peak decay comparison figure")
print("="*70)

# Selected cases (moderate size for feasible computation):
# High R² (smooth): n=8685847, peak_step/steps=0.479, max_digits=486622, steps=165
# Low R² (staircase): n=44170959, peak_step/steps=0.288, max_digits=495322, steps=170

case_high = {"n": 8685847,  "label": "Smooth decay (peak_step/steps = 0.48)"}
case_low  = {"n": 44170959, "label": "Staircase decay (peak_step/steps = 0.29)"}

def compute_full_trajectory(n_val, max_steps=2000):
    """Compute full juggler trajectory, return list of digit counts."""
    x = mpz(n_val)
    digit_counts = [int(x.num_digits())]
    step = 0
    while x != 1 and step < max_steps:
        x = juggler_step(x)
        digit_counts.append(int(x.num_digits()))
        step += 1
        if step % 20 == 0:
            print(f"      step {step}, digits={digit_counts[-1]:,}")
    return digit_counts

for case_info in [case_high, case_low]:
    n = case_info["n"]
    print(f"\n  Computing trajectory for n={n:,} …")
    t0 = time.time()
    traj = compute_full_trajectory(n)
    t1 = time.time()
    case_info["trajectory"] = traj
    case_info["steps"] = len(traj) - 1
    case_info["peak_step"] = np.argmax(traj)
    case_info["max_digits"] = max(traj)
    case_info["time"] = t1 - t0
    print(f"    Done: {case_info['steps']} steps, peak at step {case_info['peak_step']}, "
          f"max_digits={case_info['max_digits']:,}, time={case_info['time']:.1f}s")

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Post-peak decay comparison: smooth vs. staircase trajectories",
             fontsize=14, fontweight='bold')

for ax, case_info in zip(axes, [case_high, case_low]):
    traj = case_info["trajectory"]
    peak = case_info["peak_step"]
    n = case_info["n"]

    # Post-peak data
    post_peak_digits = traj[peak:]
    post_peak_steps = np.arange(len(post_peak_digits))

    # Log of digit counts for fitting
    log_digits = np.log(np.array(post_peak_digits, dtype=float))

    # Exponential fit: log(digits) = a - lambda * step
    # Use linear regression on log data
    slope_fit, intercept_fit, r_val, p_val, se = stats.linregress(post_peak_steps, log_digits)
    lam = -slope_fit  # decay rate
    R2_fit = r_val ** 2

    case_info["lambda"] = lam
    case_info["R2"] = R2_fit

    # Plot
    ax.semilogy(post_peak_steps, post_peak_digits, 'b-', alpha=0.7, linewidth=0.8,
                label="Actual digit count")
    fit_line = np.exp(intercept_fit + slope_fit * post_peak_steps)
    ax.semilogy(post_peak_steps, fit_line, 'r--', linewidth=2.0, alpha=0.8,
                label=f"Exp fit: $\\lambda$={lam:.4f}")

    ax.set_xlabel("Steps after peak", fontsize=11)
    ax.set_ylabel("Digit count (log scale)", fontsize=11)
    ax.set_title(f"n = {n:,}\n{case_info['label']}", fontsize=11)
    ax.legend(fontsize=10, loc='upper right')
    ax.annotate(f"$\\lambda$ = {lam:.4f}\n$R^2$ = {R2_fit:.4f}",
                xy=(0.05, 0.08), xycoords='axes fraction',
                fontsize=11, fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig5_decay_comparison.pdf"), dpi=300, bbox_inches='tight')
fig.savefig(os.path.join(FIG_DIR, "fig5_decay_comparison.png"), dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"\n  Figure saved to {FIG_DIR}/fig5_decay_comparison.{{pdf,png}}")

task3_lines = []
task3_lines.append("TASK 3: Post-Peak Decay Comparison (Fig. 5)")
task3_lines.append("=" * 70)
task3_lines.append("")
task3_lines.append("Selected cases:")
task3_lines.append("")
for lbl, ci in [("Smooth (high R²)", case_high), ("Staircase (low R²)", case_low)]:
    task3_lines.append(f"  {lbl}:")
    task3_lines.append(f"    n             = {ci['n']:,}")
    task3_lines.append(f"    Total steps   = {ci['steps']}")
    task3_lines.append(f"    Peak step     = {ci['peak_step']}")
    task3_lines.append(f"    Max digits    = {ci['max_digits']:,}")
    task3_lines.append(f"    peak/steps    = {ci['peak_step']/ci['steps']:.3f}")
    task3_lines.append(f"    lambda        = {ci['lambda']:.6f}")
    task3_lines.append(f"    R^2           = {ci['R2']:.6f}")
    task3_lines.append(f"    Compute time  = {ci['time']:.1f}s")
    task3_lines.append("")
task3_lines.append("Observation:")
task3_lines.append(f"  The smooth case (R^2 = {case_high['R2']:.4f}) shows near-perfect")
task3_lines.append(f"  exponential decay, while the staircase case (R^2 = {case_low['R2']:.4f})")
task3_lines.append(f"  exhibits plateau-and-drop behavior, characteristic of trajectories")
task3_lines.append(f"  that spend extended intervals near even values.")
task3_lines.append("")
task3_lines.append(f"Figure saved as: fig5_decay_comparison.{{pdf,png}}")

task3_text = "\n".join(task3_lines)
print(task3_text)
results["task3"] = task3_text


# ══════════════════════════════════════════════════════════════════════
#  TASK 4 : Summary output
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 4: Writing summary to reviewer_improvements.txt")
print("="*70)

header = [
    "Reviewer Improvements: Supplementary Analysis Results",
    "=" * 70,
    f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
    f"Data source: verification_100000000.json ({len(extreme_cases):,} extreme cases)",
    "",
    ""
]

full_text = "\n".join(header)
full_text += results["task1"] + "\n\n\n"
full_text += results["task2"] + "\n\n\n"
full_text += results["task3"] + "\n"

with open(OUT_TXT, "w") as f:
    f.write(full_text)

print(f"\n  All results written to: {OUT_TXT}")
print(f"  Figure written to: {FIG_DIR}/fig5_decay_comparison.{{pdf,png}}")
print("\nDone.")
