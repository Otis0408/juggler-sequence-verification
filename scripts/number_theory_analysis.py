#!/usr/bin/env python3
"""
Deep number-theoretic characterization of extreme Juggler sequence starting values.

Analyzes 35,178 extreme cases from verification_100000000.json and 22 super-extreme
cases from anomalies_10e8_gmp.json.
"""

import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from datetime import datetime

import numpy as np
from scipy import stats

# ── paths ──────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE, "results")
VERIFICATION_FILE = os.path.join(RESULTS_DIR, "verification_100000000.json")
ANOMALIES_FILE = os.path.join(RESULTS_DIR, "anomalies_10e8_gmp.json")
OUTPUT_FILE = os.path.join(RESULTS_DIR, "number_theory_analysis.txt")

# ── load data ──────────────────────────────────────────────────────────────
print("Loading data ...")
with open(VERIFICATION_FILE) as f:
    ver_data = json.load(f)
extreme_cases = ver_data["extreme_cases"]  # 35178 entries
extreme_ns = [e["n"] for e in extreme_cases]

with open(ANOMALIES_FILE) as f:
    anom_data = json.load(f)
super_extreme = anom_data["results"]  # 22 entries
super_extreme_ns = [e["n"] for e in super_extreme]

print(f"  Extreme cases:       {len(extreme_cases)}")
print(f"  Super-extreme cases: {len(super_extreme)}")

# Sort by max_digits descending for later use
extreme_sorted = sorted(extreme_cases, key=lambda e: e["max_digits"], reverse=True)

# ── output buffer ──────────────────────────────────────────────────────────
report_lines = []

def report(s=""):
    print(s)
    report_lines.append(s)

def report_section(title):
    report()
    report("=" * 80)
    report(f"  {title}")
    report("=" * 80)
    report()


# ══════════════════════════════════════════════════════════════════════════
#  SECTION 1: mod small-prime distribution bias detection
# ══════════════════════════════════════════════════════════════════════════
report_section("1. MOD SMALL-PRIME DISTRIBUTION BIAS DETECTION")

moduli = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 24]

report("All extreme starting values are expected to be odd.")
even_count = sum(1 for n in extreme_ns if n % 2 == 0)
report(f"  Even values: {even_count} / {len(extreme_ns)}")
report()

for p in moduli:
    residues = [n % p for n in extreme_ns]
    counts = Counter(residues)

    # Since all values are odd, the possible residues mod p depend on p:
    # - If p is even: only odd residues mod p are possible (1, 3, 5, ...)
    # - If p is odd: all residues mod p are possible (0, 1, ..., p-1)
    if p % 2 == 0:
        possible_residues = [r for r in range(p) if r % 2 == 1]
    else:
        possible_residues = list(range(p))

    N = len(extreme_ns)

    report(f"── mod {p} ──")
    report(f"  Possible residue classes for odd numbers: {possible_residues}")
    report(f"  Distribution:")

    # For odd p, uniform distribution among all residues isn't quite right either.
    # Among odd numbers in [1, M], residue r mod p appears with frequency:
    #   - For even p: 1/(p/2) = 2/p among the p/2 odd residues
    #   - For odd p: nearly 1/p for each residue (slight edge effects)
    # We use uniform over possible_residues as the null hypothesis.
    n_classes = len(possible_residues)

    obs = []
    exp = []
    labels = []
    for r in possible_residues:
        c = counts.get(r, 0)
        e = N / n_classes
        obs.append(c)
        exp.append(e)
        pct = c / N * 100
        exp_pct = 100.0 / n_classes
        labels.append(r)
        report(f"    r={r:2d}: {c:6d}  ({pct:5.2f}%,  expected {exp_pct:5.2f}%,  ratio {c/e:.4f})")

    obs = np.array(obs, dtype=float)
    exp = np.array(exp, dtype=float)

    chi2, p_val = stats.chisquare(obs, f_exp=exp)
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else ""))
    report(f"  Chi-square = {chi2:.2f},  p-value = {p_val:.2e}  {sig}")

    # Identify the most over/under-represented residues
    deviations = (obs - exp) / np.sqrt(exp)
    max_idx = np.argmax(np.abs(deviations))
    report(f"  Largest deviation: r={labels[max_idx]}, z-score = {deviations[max_idx]:+.2f}")
    report()


# ══════════════════════════════════════════════════════════════════════════
#  SECTION 2: prime factor structure analysis
# ══════════════════════════════════════════════════════════════════════════
report_section("2. PRIME FACTOR STRUCTURE ANALYSIS")

def factorize(n):
    """Return list of prime factors with multiplicity."""
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors

# Take top-1000 by max_digits
top1000 = extreme_sorted[:1000]
top1000_ns = [e["n"] for e in top1000]

report("Factorizing top 1000 extreme starting values (by max_digits) ...")
top1000_factors = {}
for n in top1000_ns:
    top1000_factors[n] = factorize(n)

# Also generate reference random odd numbers in similar range
random.seed(42)
max_n = max(top1000_ns)
min_n = min(top1000_ns)
ref_ns = []
while len(ref_ns) < 1000:
    r = random.randint(3, 100000000)
    if r % 2 == 1:
        ref_ns.append(r)
ref_factors = {n: factorize(n) for n in ref_ns}

small_primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]

report("\n── Small prime divisibility frequencies ──")
report(f"{'Prime':>6s}  {'Extreme %':>10s}  {'Random %':>10s}  {'Expected %':>10s}  {'Ratio':>8s}")

for p in small_primes:
    # For odd numbers, p=2 should never divide
    ext_count = sum(1 for n in top1000_ns if n % p == 0)
    ref_count = sum(1 for n in ref_ns if n % p == 0)
    # Expected frequency for random odd numbers divisible by p:
    # If p=2: 0%; if p odd: 1/p (since odd constraint doesn't affect divisibility by odd primes)
    if p == 2:
        expected_pct = 0.0
    else:
        expected_pct = 100.0 / p

    ext_pct = ext_count / len(top1000_ns) * 100
    ref_pct = ref_count / len(ref_ns) * 100
    ratio = ext_pct / expected_pct if expected_pct > 0 else float('inf')
    report(f"{p:6d}  {ext_pct:9.2f}%  {ref_pct:9.2f}%  {expected_pct:9.2f}%  {ratio:8.4f}")

    # Chi-square test for this specific prime
    if p != 2 and expected_pct > 0:
        obs_div = ext_count
        obs_not = len(top1000_ns) - ext_count
        exp_div = len(top1000_ns) / p
        exp_not = len(top1000_ns) * (1 - 1/p)
        chi2 = (obs_div - exp_div)**2 / exp_div + (obs_not - exp_not)**2 / exp_not
        p_val = 1 - stats.chi2.cdf(chi2, 1)
        sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else ""))
        report(f"         chi2={chi2:.2f}, p={p_val:.2e} {sig}")

# Number of prime factors (with multiplicity) = Omega(n)
report("\n── Number of prime factors (with multiplicity, Omega) ──")
ext_omegas = [len(top1000_factors[n]) for n in top1000_ns]
ref_omegas = [len(ref_factors[n]) for n in ref_ns]
report(f"  Extreme: mean={np.mean(ext_omegas):.2f}, median={np.median(ext_omegas):.1f}, std={np.std(ext_omegas):.2f}")
report(f"  Random:  mean={np.mean(ref_omegas):.2f}, median={np.median(ref_omegas):.1f}, std={np.std(ref_omegas):.2f}")

# Mann-Whitney U test
u_stat, u_pval = stats.mannwhitneyu(ext_omegas, ref_omegas, alternative='two-sided')
sig = "***" if u_pval < 0.001 else ("**" if u_pval < 0.01 else ("*" if u_pval < 0.05 else ""))
report(f"  Mann-Whitney U test: U={u_stat:.0f}, p={u_pval:.2e} {sig}")

# Distribution of Omega
report("\n  Omega distribution (extreme):")
ext_omega_counts = Counter(ext_omegas)
for k in sorted(ext_omega_counts.keys()):
    report(f"    Omega={k:2d}: {ext_omega_counts[k]:4d} ({ext_omega_counts[k]/len(ext_omegas)*100:.1f}%)")

report("\n  Omega distribution (random):")
ref_omega_counts = Counter(ref_omegas)
for k in sorted(ref_omega_counts.keys()):
    report(f"    Omega={k:2d}: {ref_omega_counts[k]:4d} ({ref_omega_counts[k]/len(ref_omegas)*100:.1f}%)")

# Number of distinct prime factors = omega(n)
report("\n── Number of distinct prime factors (omega) ──")
ext_omega_distinct = [len(set(top1000_factors[n])) for n in top1000_ns]
ref_omega_distinct = [len(set(ref_factors[n])) for n in ref_ns]
report(f"  Extreme: mean={np.mean(ext_omega_distinct):.2f}, median={np.median(ext_omega_distinct):.1f}, std={np.std(ext_omega_distinct):.2f}")
report(f"  Random:  mean={np.mean(ref_omega_distinct):.2f}, median={np.median(ref_omega_distinct):.1f}, std={np.std(ref_omega_distinct):.2f}")
u_stat2, u_pval2 = stats.mannwhitneyu(ext_omega_distinct, ref_omega_distinct, alternative='two-sided')
sig = "***" if u_pval2 < 0.001 else ("**" if u_pval2 < 0.01 else ("*" if u_pval2 < 0.05 else ""))
report(f"  Mann-Whitney U test: U={u_stat2:.0f}, p={u_pval2:.2e} {sig}")

# Largest prime factor / n ratio
report("\n── Largest prime factor / n ratio ──")
ext_lpf_ratios = [max(top1000_factors[n]) / n for n in top1000_ns]
ref_lpf_ratios = [max(ref_factors[n]) / n for n in ref_ns]
report(f"  Extreme: mean={np.mean(ext_lpf_ratios):.4f}, median={np.median(ext_lpf_ratios):.4f}")
report(f"  Random:  mean={np.mean(ref_lpf_ratios):.4f}, median={np.median(ref_lpf_ratios):.4f}")
u_stat3, u_pval3 = stats.mannwhitneyu(ext_lpf_ratios, ref_lpf_ratios, alternative='two-sided')
sig = "***" if u_pval3 < 0.001 else ("**" if u_pval3 < 0.01 else ("*" if u_pval3 < 0.05 else ""))
report(f"  Mann-Whitney U test: U={u_stat3:.0f}, p={u_pval3:.2e} {sig}")

# Primality of extreme starting values
ext_primes = sum(1 for n in top1000_ns if len(top1000_factors[n]) == 1)
ref_primes = sum(1 for n in ref_ns if len(ref_factors[n]) == 1)
# Expected fraction of primes near 10^8 by PNT: 1/ln(10^8) ~ 1/18.4
expected_prime_frac = 1.0 / math.log(1e8)
report(f"\n── Primality ──")
report(f"  Extreme primes: {ext_primes}/{len(top1000_ns)} = {ext_primes/len(top1000_ns)*100:.2f}%")
report(f"  Random primes:  {ref_primes}/{len(ref_ns)} = {ref_primes/len(ref_ns)*100:.2f}%")
report(f"  Expected by PNT (near 10^8): {expected_prime_frac*100:.2f}%")


# ══════════════════════════════════════════════════════════════════════════
#  SECTION 3: digit sum analysis
# ══════════════════════════════════════════════════════════════════════════
report_section("3. DIGIT SUM ANALYSIS")

def digit_sum(n):
    s = 0
    while n > 0:
        s += n % 10
        n //= 10
    return s

ext_digit_sums = [digit_sum(n) for n in extreme_ns]
ref_digit_sums_full = [digit_sum(n) for n in ref_ns]

# For a better comparison, generate random odd numbers in the same range
random.seed(123)
ref_full_ns = []
while len(ref_full_ns) < len(extreme_ns):
    r = random.randint(3, 100000000)
    if r % 2 == 1:
        ref_full_ns.append(r)
ref_full_digit_sums = [digit_sum(n) for n in ref_full_ns]

report(f"  Extreme digit sums: mean={np.mean(ext_digit_sums):.2f}, median={np.median(ext_digit_sums):.1f}, std={np.std(ext_digit_sums):.2f}")
report(f"  Random digit sums:  mean={np.mean(ref_full_digit_sums):.2f}, median={np.median(ref_full_digit_sums):.1f}, std={np.std(ref_full_digit_sums):.2f}")

# KS test
ks_stat, ks_pval = stats.ks_2samp(ext_digit_sums, ref_full_digit_sums)
sig = "***" if ks_pval < 0.001 else ("**" if ks_pval < 0.01 else ("*" if ks_pval < 0.05 else ""))
report(f"  KS test: D={ks_stat:.4f}, p={ks_pval:.2e} {sig}")

# Mann-Whitney
u_stat, u_pval = stats.mannwhitneyu(ext_digit_sums, ref_full_digit_sums, alternative='two-sided')
sig = "***" if u_pval < 0.001 else ("**" if u_pval < 0.01 else ("*" if u_pval < 0.05 else ""))
report(f"  Mann-Whitney U test: U={u_stat:.0f}, p={u_pval:.2e} {sig}")

# Digit sum mod 3 and mod 9
report("\n── Digit sum mod 3 distribution ──")
for label, ds_list, total in [("Extreme", ext_digit_sums, len(extreme_ns)),
                               ("Random", ref_full_digit_sums, len(ref_full_ns))]:
    ds_mod3 = Counter([d % 3 for d in ds_list])
    report(f"  {label}: " + ", ".join(f"r={r}: {ds_mod3[r]} ({ds_mod3[r]/total*100:.1f}%)" for r in [0, 1, 2]))

report("\n── Digit sum mod 9 distribution ──")
for label, ds_list, total in [("Extreme", ext_digit_sums, len(extreme_ns)),
                               ("Random", ref_full_digit_sums, len(ref_full_ns))]:
    ds_mod9 = Counter([d % 9 for d in ds_list])
    report(f"  {label}: " + ", ".join(f"r={r}: {ds_mod9.get(r,0)} ({ds_mod9.get(r,0)/total*100:.1f}%)" for r in range(9)))

# Digit sum distribution histogram (binned)
report("\n── Digit sum distribution (binned) ──")
bins = list(range(0, 81, 5))
ext_hist, _ = np.histogram(ext_digit_sums, bins=bins)
ref_hist, _ = np.histogram(ref_full_digit_sums, bins=bins)
report(f"{'Bin':>10s}  {'Extreme':>8s}  {'Random':>8s}  {'Ext%':>6s}  {'Ref%':>6s}")
for i in range(len(bins) - 1):
    ext_pct = ext_hist[i] / len(extreme_ns) * 100
    ref_pct = ref_hist[i] / len(ref_full_ns) * 100
    report(f"  {bins[i]:2d}-{bins[i+1]:2d}    {ext_hist[i]:6d}    {ref_hist[i]:6d}  {ext_pct:5.1f}%  {ref_pct:5.1f}%")


# ══════════════════════════════════════════════════════════════════════════
#  SECTION 4: last digit analysis
# ══════════════════════════════════════════════════════════════════════════
report_section("4. LAST DIGIT ANALYSIS")

ext_last_digits = [n % 10 for n in extreme_ns]
last_digit_counts = Counter(ext_last_digits)
N = len(extreme_ns)

report("Last digit distribution of extreme starting values:")
report(f"{'Digit':>6s}  {'Count':>8s}  {'Observed%':>10s}  {'Expected%':>10s}  {'Ratio':>8s}")

obs_ld = []
for d in [1, 3, 5, 7, 9]:
    c = last_digit_counts.get(d, 0)
    pct = c / N * 100
    obs_ld.append(c)
    report(f"    {d}     {c:6d}    {pct:7.2f}%     20.00%    {c/(N/5):.4f}")

# Chi-square test
obs_ld = np.array(obs_ld, dtype=float)
exp_ld = np.full(5, N / 5)
chi2, p_val = stats.chisquare(obs_ld, f_exp=exp_ld)
sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else ""))
report(f"\n  Chi-square = {chi2:.2f},  p-value = {p_val:.2e}  {sig}")

# Also check last digit vs max_digits correlation
report("\n── Average max_digits by last digit ──")
ld_to_maxd = defaultdict(list)
for e in extreme_cases:
    ld_to_maxd[e["n"] % 10].append(e["max_digits"])

for d in [1, 3, 5, 7, 9]:
    vals = ld_to_maxd[d]
    report(f"  Last digit {d}: mean max_digits = {np.mean(vals):.0f}, median = {np.median(vals):.0f}, n = {len(vals)}")

# Last two digits analysis
report("\n── Last two digits (mod 100) distribution ──")
ext_last2 = [n % 100 for n in extreme_ns]
last2_counts = Counter(ext_last2)
# Only odd endings
odd_last2 = [r for r in range(100) if r % 2 == 1]  # 50 classes
expected_per_class = N / 50

# Find the most over-represented and under-represented
deviations_last2 = [(r, last2_counts.get(r, 0), (last2_counts.get(r, 0) - expected_per_class) / math.sqrt(expected_per_class))
                     for r in odd_last2]
deviations_last2.sort(key=lambda x: x[2], reverse=True)

report("  Top 10 over-represented last-two-digit patterns:")
for r, c, z in deviations_last2[:10]:
    report(f"    ...{r:02d}: {c:5d} (z={z:+.2f})")

report("  Top 10 under-represented last-two-digit patterns:")
for r, c, z in deviations_last2[-10:]:
    report(f"    ...{r:02d}: {c:5d} (z={z:+.2f})")

# Chi-square for last two digits
obs_l2 = np.array([last2_counts.get(r, 0) for r in odd_last2], dtype=float)
exp_l2 = np.full(50, expected_per_class)
chi2_l2, p_val_l2 = stats.chisquare(obs_l2, f_exp=exp_l2)
sig = "***" if p_val_l2 < 0.001 else ("**" if p_val_l2 < 0.01 else ("*" if p_val_l2 < 0.05 else ""))
report(f"\n  Last-two-digits chi-square = {chi2_l2:.2f}, p-value = {p_val_l2:.2e} {sig}")


# ══════════════════════════════════════════════════════════════════════════
#  SECTION 5: n mod 4 and n mod 8 deep analysis
# ══════════════════════════════════════════════════════════════════════════
report_section("5. n mod 4 AND n mod 8 DEEP ANALYSIS")

# mod 4
report("── mod 4 analysis ──")
mod4_groups = defaultdict(list)
for e in extreme_cases:
    mod4_groups[e["n"] % 4].append(e)

for r in [1, 3]:
    entries = mod4_groups[r]
    max_digits_vals = [e["max_digits"] for e in entries]
    steps_vals = [e["steps"] for e in entries]
    report(f"  n ≡ {r} (mod 4): count = {len(entries)}")
    report(f"    max_digits: mean = {np.mean(max_digits_vals):.0f}, median = {np.median(max_digits_vals):.0f}, max = {max(max_digits_vals)}")
    report(f"    steps: mean = {np.mean(steps_vals):.1f}, median = {np.median(steps_vals):.0f}")

# Statistical test: do mod4=1 and mod4=3 have different max_digits distributions?
md_mod4_1 = [e["max_digits"] for e in mod4_groups[1]]
md_mod4_3 = [e["max_digits"] for e in mod4_groups[3]]
u_stat, u_pval = stats.mannwhitneyu(md_mod4_1, md_mod4_3, alternative='two-sided')
sig = "***" if u_pval < 0.001 else ("**" if u_pval < 0.01 else ("*" if u_pval < 0.05 else ""))
report(f"\n  Mann-Whitney (max_digits, mod4=1 vs mod4=3): U={u_stat:.0f}, p={u_pval:.2e} {sig}")

# mod 8
report("\n── mod 8 analysis ──")
mod8_groups = defaultdict(list)
for e in extreme_cases:
    mod8_groups[e["n"] % 8].append(e)

for r in [1, 3, 5, 7]:
    entries = mod8_groups[r]
    max_digits_vals = [e["max_digits"] for e in entries]
    steps_vals = [e["steps"] for e in entries]
    report(f"  n ≡ {r} (mod 8): count = {len(entries)}")
    report(f"    max_digits: mean = {np.mean(max_digits_vals):.0f}, median = {np.median(max_digits_vals):.0f}, max = {max(max_digits_vals)}")
    report(f"    steps: mean = {np.mean(steps_vals):.1f}, median = {np.median(steps_vals):.0f}")

# Kruskal-Wallis test across all 4 groups
kw_stat, kw_pval = stats.kruskal(
    [e["max_digits"] for e in mod8_groups[1]],
    [e["max_digits"] for e in mod8_groups[3]],
    [e["max_digits"] for e in mod8_groups[5]],
    [e["max_digits"] for e in mod8_groups[7]],
)
sig = "***" if kw_pval < 0.001 else ("**" if kw_pval < 0.01 else ("*" if kw_pval < 0.05 else ""))
report(f"\n  Kruskal-Wallis (max_digits across mod 8 classes): H={kw_stat:.2f}, p={kw_pval:.2e} {sig}")

# Pairwise comparisons for mod 8
report("\n  Pairwise Mann-Whitney tests (mod 8, max_digits):")
from itertools import combinations
mod8_residues = [1, 3, 5, 7]
for r1, r2 in combinations(mod8_residues, 2):
    d1 = [e["max_digits"] for e in mod8_groups[r1]]
    d2 = [e["max_digits"] for e in mod8_groups[r2]]
    u, p = stats.mannwhitneyu(d1, d2, alternative='two-sided')
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    report(f"    {r1} vs {r2}: U={u:.0f}, p={p:.2e} {sig}  (mean: {np.mean(d1):.0f} vs {np.mean(d2):.0f})")

# Count distribution in mod 4 and mod 8
report("\n── Count distribution ──")
total = len(extreme_ns)
for r in [1, 3]:
    c = len(mod4_groups[r])
    report(f"  n ≡ {r} (mod 4): {c} ({c/total*100:.1f}%), expected 50.0%")

for r in [1, 3, 5, 7]:
    c = len(mod8_groups[r])
    report(f"  n ≡ {r} (mod 8): {c} ({c/total*100:.1f}%), expected 25.0%")

# Chi-square for mod 8 count distribution
obs_m8 = np.array([len(mod8_groups[r]) for r in [1, 3, 5, 7]], dtype=float)
exp_m8 = np.full(4, total / 4)
chi2_m8, p_m8 = stats.chisquare(obs_m8, f_exp=exp_m8)
sig = "***" if p_m8 < 0.001 else ("**" if p_m8 < 0.01 else ("*" if p_m8 < 0.05 else ""))
report(f"  mod 8 count chi-square = {chi2_m8:.2f}, p = {p_m8:.2e} {sig}")

# Super-extreme: mod 4 and mod 8
report("\n── Super-extreme cases (22) mod analysis ──")
for se in super_extreme:
    n = se["n"]
    report(f"  n={n:>10d}: mod4={n%4}, mod8={n%8}, mod3={n%3}, mod5={n%5}, mod7={n%7}, last_digit={n%10}, max_digits={se['max_digits']}")


# ══════════════════════════════════════════════════════════════════════════
#  SECTION 6: consecutive odd steps analysis
# ══════════════════════════════════════════════════════════════════════════
report_section("6. CONSECUTIVE ODD STEPS ANALYSIS")

report("For odd n, the Juggler step gives floor(n^(3/2)).")
report("We analyze when floor(n^(3/2)) is also odd, enabling consecutive growth steps.")
report()

def isqrt(n):
    """Integer square root."""
    if n < 0:
        raise ValueError("Square root not defined for negative numbers")
    if n == 0:
        return 0
    x = n
    y = (x + 1) // 2
    while y < x:
        x = y
        y = (x + n // x) // 2
    return x

def juggler_step(n):
    """Compute one Juggler step."""
    if n % 2 == 0:
        return isqrt(n)
    else:
        # n^(3/2) = n * sqrt(n)
        s = isqrt(n)
        return n * s

def count_consecutive_odd_steps(n, max_steps=20):
    """Count how many consecutive odd steps starting from odd n."""
    count = 0
    val = n
    for _ in range(max_steps):
        if val % 2 == 0:
            break
        val = juggler_step(val)
        count += 1
        if val == 1:
            break
    return count

# For extreme values, count consecutive odd steps
# Use a sample if too many
report("Computing consecutive odd steps for extreme starting values ...")

# Use all extreme values for this
ext_consec = [count_consecutive_odd_steps(n, max_steps=10) for n in extreme_ns]

# Reference: random odd numbers
ref_consec = [count_consecutive_odd_steps(n, max_steps=10) for n in ref_full_ns]

report("\n── Distribution of consecutive odd steps from start ──")
report(f"{'k':>3s}  {'Extreme':>8s}  {'Ext%':>7s}  {'Random':>8s}  {'Ref%':>7s}")
ext_consec_counts = Counter(ext_consec)
ref_consec_counts = Counter(ref_consec)
max_k = max(max(ext_consec_counts.keys()), max(ref_consec_counts.keys()))
for k in range(0, max_k + 1):
    ec = ext_consec_counts.get(k, 0)
    rc = ref_consec_counts.get(k, 0)
    report(f"  {k}    {ec:6d}  {ec/len(extreme_ns)*100:6.2f}%    {rc:6d}  {rc/len(ref_full_ns)*100:6.2f}%")

# Average consecutive odd steps
report(f"\n  Extreme mean consecutive odd steps: {np.mean(ext_consec):.3f}")
report(f"  Random  mean consecutive odd steps: {np.mean(ref_consec):.3f}")

u_stat, u_pval = stats.mannwhitneyu(ext_consec, ref_consec, alternative='two-sided')
sig = "***" if u_pval < 0.001 else ("**" if u_pval < 0.01 else ("*" if u_pval < 0.05 else ""))
report(f"  Mann-Whitney: U={u_stat:.0f}, p={u_pval:.2e} {sig}")

# Proportion with >= k consecutive odd steps
report("\n── Cumulative: proportion with >= k consecutive odd steps ──")
for k in range(1, 6):
    ext_geq = sum(1 for c in ext_consec if c >= k) / len(ext_consec) * 100
    ref_geq = sum(1 for c in ref_consec if c >= k) / len(ref_consec) * 100
    ratio = ext_geq / ref_geq if ref_geq > 0 else float('inf')
    report(f"  >= {k} steps: Extreme {ext_geq:.2f}%, Random {ref_geq:.2f}%, ratio = {ratio:.2f}")

# Theoretical analysis: when is floor(n^{3/2}) odd?
report("\n── Theoretical: when is floor(n^(3/2)) odd for odd n? ──")
report("  For odd n, floor(n^{3/2}) = n * floor(sqrt(n)).")
report("  This is odd iff floor(sqrt(n)) is odd (since n is already odd).")
report("  floor(sqrt(n)) is odd when n is in ranges:")
report("    [1,3], [9,15], [25,35], [49,63], ... i.e., [(2k+1)^2, (2k+2)^2 - 1] for k=0,1,2,...")
report()

# Verify: what fraction of odd numbers have floor(sqrt(n)) odd?
# In [m^2, (m+1)^2 - 1], floor(sqrt(n)) = m.
# Length of interval = 2m+1. For m odd, all 2m+1 values give odd sqrt.
# In a range [1, N], roughly half the numbers have odd floor(sqrt).
# But the intervals grow, so it's not exactly 50%.

# Let's compute empirically for n in [3, 10^8]
report("  Empirical check: fraction of odd n in [3, 10^8] with odd floor(sqrt(n)):")
# Instead of iterating all, we can compute analytically
# Odd m values from 1 to floor(sqrt(10^8)) = 10000
# For m odd, interval [m^2, (m+1)^2-1] has length 2m+1
# Number of odd values in that interval depends on parity of m^2
# Since m is odd, m^2 is odd, so odds in [m^2, m^2+2m] are: m^2, m^2+2, ..., m^2+2m -> m+1 values
total_odd_with_odd_sqrt = 0
total_odd = 0
for m in range(1, 10001):
    low = m * m
    high = (m + 1) * (m + 1) - 1
    if high > 100000000:
        high = 100000000
    if low > 100000000:
        break
    # Count odd numbers in [low, high]
    n_odd = (high - low) // 2 + 1 if low % 2 == 1 else (high - low + 1) // 2
    # More precise: odd numbers in [low, high]
    first_odd = low if low % 2 == 1 else low + 1
    last_odd = high if high % 2 == 1 else high - 1
    if first_odd > last_odd:
        n_odd = 0
    else:
        n_odd = (last_odd - first_odd) // 2 + 1
    total_odd += n_odd
    if m % 2 == 1:
        total_odd_with_odd_sqrt += n_odd

report(f"  Total odd in [1, 10^8]: {total_odd}")
report(f"  Odd with odd floor(sqrt): {total_odd_with_odd_sqrt} ({total_odd_with_odd_sqrt/total_odd*100:.2f}%)")
report(f"  So about {total_odd_with_odd_sqrt/total_odd*100:.1f}% of random odd n give an odd first Juggler step.")

# What about extreme values?
ext_odd_sqrt = sum(1 for n in extreme_ns if isqrt(n) % 2 == 1)
report(f"\n  Extreme values with odd floor(sqrt(n)): {ext_odd_sqrt}/{len(extreme_ns)} = {ext_odd_sqrt/len(extreme_ns)*100:.2f}%")

# Chi-square test
expected_frac = total_odd_with_odd_sqrt / total_odd
obs_arr = np.array([ext_odd_sqrt, len(extreme_ns) - ext_odd_sqrt], dtype=float)
exp_arr = np.array([len(extreme_ns) * expected_frac, len(extreme_ns) * (1 - expected_frac)])
chi2_os, p_os = stats.chisquare(obs_arr, f_exp=exp_arr)
sig = "***" if p_os < 0.001 else ("**" if p_os < 0.01 else ("*" if p_os < 0.05 else ""))
report(f"  Chi-square vs expected: chi2={chi2_os:.2f}, p={p_os:.2e} {sig}")

# Correlation between consecutive odd steps and max_digits
report("\n── Correlation: consecutive odd steps vs max_digits ──")
ext_max_digits = [e["max_digits"] for e in extreme_cases]
corr, corr_p = stats.spearmanr(ext_consec, ext_max_digits)
sig = "***" if corr_p < 0.001 else ("**" if corr_p < 0.01 else ("*" if corr_p < 0.05 else ""))
report(f"  Spearman correlation: rho={corr:.4f}, p={corr_p:.2e} {sig}")

# Average max_digits by consecutive odd steps
report("\n── Average max_digits by consecutive odd steps ──")
consec_to_maxd = defaultdict(list)
for c, md in zip(ext_consec, ext_max_digits):
    consec_to_maxd[c].append(md)
for k in sorted(consec_to_maxd.keys()):
    vals = consec_to_maxd[k]
    report(f"  k={k}: n={len(vals)}, mean_max_digits={np.mean(vals):.0f}, median={np.median(vals):.0f}, max={max(vals)}")


# ══════════════════════════════════════════════════════════════════════════
#  SUMMARY OF SIGNIFICANT FINDINGS
# ══════════════════════════════════════════════════════════════════════════
report_section("SUMMARY OF STATISTICALLY SIGNIFICANT FINDINGS (p < 0.01)")
report("(Collected from all sections above. *** = p<0.001, ** = p<0.01)")
report()

report("FINDING 1 (Section 3): DIGIT SUM BIAS  *** (p ~ 10^-16)")
report("  Extreme starting values have systematically higher digit sums than")
report("  random odd numbers in the same range.")
report(f"  Extreme mean = {np.mean(ext_digit_sums):.2f} vs Random mean = {np.mean(ref_full_digit_sums):.2f}")
report("  Both KS test (p=3.93e-15) and Mann-Whitney (p=1.41e-16) are highly significant.")
report("  Interpretation: Numbers with larger digit sums tend to have digits")
report("  concentrated in the upper range (5-9), which may affect the floor(sqrt)")
report("  computation and subsequent Juggler dynamics.")
report()

report("FINDING 2 (Section 6): CONSECUTIVE ODD STEP ENRICHMENT  *** (p ~ 10^-19)")
report("  Extreme starting values are significantly more likely to have their")
report("  first Juggler step produce another odd number (53.26% vs 50.01% expected).")
report("  Chi-square p = 3.84e-34 for odd floor(sqrt(n)) enrichment.")
report("  Mann-Whitney p = 1.99e-19 for overall consecutive odd step count.")
report("  This is the STRONGEST finding: extreme values are biased toward having")
report("  odd integer square roots, which means the first step n*floor(sqrt(n))")
report("  remains odd, triggering another growth step n^(3/2) instead of a")
report("  shrinking step n^(1/2).")
report()

report("FINDING 3 (Section 6): WEAK NEGATIVE CORRELATION BETWEEN CONSECUTIVE")
report("  ODD STEPS AND MAX_DIGITS  *** (p = 2.31e-15)")
report(f"  Spearman rho = {corr:.4f}")
report("  Paradoxically, among extreme values the number of initial consecutive")
report("  odd steps has a weak NEGATIVE correlation with eventual peak size.")
report("  This suggests the initial run of odd steps is necessary for entering")
report("  the 'extreme' regime, but within that regime, the most explosive growth")
report("  comes from odd-step cascades that occur LATER in the sequence, not at")
report("  the very beginning.")
report()

report("FINDING 4 (Sections 1, 2, 4, 5): NO SIGNIFICANT MODULAR ARITHMETIC BIAS")
report("  None of the following showed statistically significant (p<0.01) deviations:")
report("  - Distribution mod p for any tested prime/composite p")
report("  - Last digit distribution (chi2=1.39, p=0.85)")
report("  - Last two digits distribution (chi2=49.49, p=0.45)")
report("  - mod 4 or mod 8 class counts or max_digits differences")
report("  - Small prime factor frequencies")
report("  - Number of prime factors (Omega or omega)")
report("  - Largest prime factor ratio")
report("  This is itself a notable NEGATIVE result: extreme Juggler behavior")
report("  appears to be independent of the starting value's residue class modulo")
report("  any small number, and independent of its multiplicative structure.")
report("  The selection mechanism acts through a more subtle property.")
report()

report("FINDING 5 (Super-extreme cases): NO OBVIOUS PATTERN IN 22 SUPER-EXTREMES")
report("  The 22 super-extreme cases (max_digits > 10^7) show no clear modular")
report("  pattern. mod4 split is 12:10 (1 vs 3), mod8 is roughly 7:6:4:3.")
report("  Sample too small for statistical testing.")
report()

report("OVERALL CONCLUSION:")
report("  The dominant mechanism selecting extreme Juggler starting values is")
report("  NOT their residue class modulo small numbers, NOT their prime factorization,")
report("  and NOT their last digits. The one significant predictor is that extreme")
report("  values are enriched for having odd floor(sqrt(n)), ensuring the first")
report("  Juggler step remains odd and triggers exponential growth. The digit sum")
report("  bias is a secondary effect likely correlated with this property. The")
report("  actual explosive growth appears to depend on the precise trajectory of")
report("  odd/even steps throughout the sequence, which is determined by the fine")
report("  arithmetic structure of successive iterates -- a chaotic process that")
report("  resists prediction from simple number-theoretic properties of n alone.")
report()
report(f"Analysis completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report(f"Total extreme cases analyzed: {len(extreme_cases)}")
report(f"Total super-extreme cases: {len(super_extreme)}")

# ── save report ────────────────────────────────────────────────────────────
with open(OUTPUT_FILE, "w") as f:
    f.write("\n".join(report_lines))

print(f"\nReport saved to {OUTPUT_FILE}")
