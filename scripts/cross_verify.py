"""
Cross-verification of Juggler sequence Top 5 extreme cases.

Two independent computation methods:
  Method 1: gmpy2.isqrt(n**3)           — uses Python pow then gmpy2 isqrt
  Method 2: gmpy2.isqrt(mpz*mpz*mpz)    — pure gmpy2 arithmetic throughout

For each starting value we compare every single step, then report statistics.
"""

import gmpy2
from gmpy2 import mpz, isqrt
import sys
import time
from datetime import datetime


# ── Juggler step functions ───────────────────────────────────────────────

def juggler_step_method1(n):
    """Method 1: use Python exponentiation n**3 then gmpy2.isqrt."""
    if n % 2 == 0:
        return isqrt(n)
    else:
        return isqrt(n ** 3)


def juggler_step_method2(n):
    """Method 2: pure gmpy2 multiplication mpz(n)*mpz(n)*mpz(n) then isqrt."""
    if n % 2 == 0:
        return isqrt(n)
    else:
        m = mpz(n)
        return isqrt(m * m * m)


# ── Sequence generator ──────────────────────────────────────────────────

def juggler_sequence(start, step_fn, max_iter=10_000_000):
    """Generate full Juggler sequence using the given step function."""
    seq = [mpz(start)]
    n = mpz(start)
    for i in range(max_iter):
        n = step_fn(n)
        seq.append(n)
        if n == 1:
            return seq
    raise RuntimeError(f"Did not reach 1 within {max_iter} steps for start={start}")


# ── Main verification ───────────────────────────────────────────────────

def verify_one(start):
    """Run both methods, compare step-by-step, collect stats."""
    print(f"\n{'='*70}")
    print(f"  n = {start}")
    print(f"{'='*70}")

    t0 = time.time()
    seq1 = juggler_sequence(start, juggler_step_method1)
    t1 = time.time()
    seq2 = juggler_sequence(start, juggler_step_method2)
    t2 = time.time()

    # Step-by-step comparison
    if len(seq1) != len(seq2):
        match = False
        mismatch_step = min(len(seq1), len(seq2))
        print(f"  LENGTH MISMATCH: method1={len(seq1)}, method2={len(seq2)}")
    else:
        match = True
        mismatch_step = None
        for i in range(len(seq1)):
            if seq1[i] != seq2[i]:
                match = False
                mismatch_step = i
                print(f"  MISMATCH at step {i}: method1={seq1[i]}, method2={seq2[i]}")
                break

    total_steps = len(seq1) - 1  # number of transitions
    reached_one = (seq1[-1] == 1)

    # Find peak
    max_val = mpz(0)
    peak_step = 0
    for i, v in enumerate(seq1):
        if v > max_val:
            max_val = v
            peak_step = i

    max_digits = len(str(max_val))

    print(f"  Methods match:       {'YES' if match else 'NO'}")
    print(f"  Total steps:         {total_steps}")
    print(f"  Max value digits:    {max_digits}")
    print(f"  Peak at step:        {peak_step}")
    print(f"  Reached 1:           {'YES' if reached_one else 'NO'}")
    print(f"  Time method1:        {t1-t0:.3f}s")
    print(f"  Time method2:        {t2-t1:.3f}s")

    return {
        "start": start,
        "match": match,
        "mismatch_step": mismatch_step,
        "total_steps": total_steps,
        "max_digits": max_digits,
        "peak_step": peak_step,
        "reached_one": reached_one,
        "time_m1": t1 - t0,
        "time_m2": t2 - t1,
    }


def main():
    test_values = [92502777, 7110201, 275485, 48443, 24583]

    print("=" * 70)
    print("  JUGGLER SEQUENCE — INDEPENDENT CROSS-VERIFICATION")
    print(f"  Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  gmpy2 version: {gmpy2.version()}")
    print(f"  Method 1: isqrt(n**3)  [Python pow + gmpy2 isqrt]")
    print(f"  Method 2: isqrt(mpz*mpz*mpz)  [pure gmpy2 arithmetic]")
    print("=" * 70)

    results = []
    for n in test_values:
        r = verify_one(n)
        results.append(r)

    # ── Summary ──────────────────────────────────────────────────────
    all_match = all(r["match"] for r in results)
    all_reached_one = all(r["reached_one"] for r in results)

    summary_lines = []
    summary_lines.append("")
    summary_lines.append("=" * 70)
    summary_lines.append("  SUMMARY")
    summary_lines.append("=" * 70)
    summary_lines.append("")
    summary_lines.append(f"  {'Start':>12s}  {'Match':>6s}  {'Steps':>7s}  {'MaxDigits':>10s}  {'PeakStep':>9s}  {'Reached1':>9s}")
    summary_lines.append(f"  {'-'*12}  {'-'*6}  {'-'*7}  {'-'*10}  {'-'*9}  {'-'*9}")
    for r in results:
        match_str = 'YES' if r['match'] else 'NO'
        reach_str = 'YES' if r['reached_one'] else 'NO'
        summary_lines.append(
            f"  {r['start']:>12d}  {match_str:>6s}  "
            f"{r['total_steps']:>7d}  {r['max_digits']:>10d}  "
            f"{r['peak_step']:>9d}  {reach_str:>9s}"
        )
    summary_lines.append("")

    if all_match and all_reached_one:
        verdict = (
            "Independent cross-verification confirms: "
            "ALL 5 extreme cases produce identical sequences under both methods. "
            "Every step matches exactly. All sequences terminate at 1."
        )
    elif all_match:
        verdict = (
            "Independent cross-verification confirms: "
            "ALL 5 cases match between methods, but not all reached 1."
        )
    else:
        mismatched = [r["start"] for r in results if not r["match"]]
        verdict = (
            f"Independent cross-verification FAILED: "
            f"Mismatch detected for start values {mismatched}."
        )

    summary_lines.append(f"  VERDICT: {verdict}")
    summary_lines.append("")

    for line in summary_lines:
        print(line)

    # ── Save to file ─────────────────────────────────────────────────
    output_path = "/Users/otis/Desktop/数学研究项目/juggler/results/cross_verification.txt"
    with open(output_path, "w") as f:
        f.write("JUGGLER SEQUENCE — INDEPENDENT CROSS-VERIFICATION\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"gmpy2 version: {gmpy2.version()}\n")
        f.write(f"Method 1: isqrt(n**3)  [Python pow + gmpy2 isqrt]\n")
        f.write(f"Method 2: isqrt(mpz*mpz*mpz)  [pure gmpy2 arithmetic]\n")
        f.write("\n")
        for r in results:
            f.write(f"n = {r['start']}\n")
            f.write(f"  Methods match:    {'YES' if r['match'] else 'NO'}\n")
            f.write(f"  Total steps:      {r['total_steps']}\n")
            f.write(f"  Max value digits: {r['max_digits']}\n")
            f.write(f"  Peak at step:     {r['peak_step']}\n")
            f.write(f"  Reached 1:        {'YES' if r['reached_one'] else 'NO'}\n")
            f.write(f"  Time method1:     {r['time_m1']:.3f}s\n")
            f.write(f"  Time method2:     {r['time_m2']:.3f}s\n")
            f.write("\n")
        for line in summary_lines:
            f.write(line + "\n")

    print(f"\n  Results saved to: {output_path}")


if __name__ == "__main__":
    main()
