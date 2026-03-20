#!/usr/bin/env python3
"""
验证"连续奇数步富集效应"在 10^9 范围 Top 20 极端案例中是否成立。

极端案例：Juggler 序列达到极大峰值的起始值。
核心问题：这些极端值的 floor(sqrt(n)) 是奇数的比例是否显著高于随机基线？
"""

import gmpy2
from gmpy2 import mpz, isqrt
import random
import json
import os
import time
from collections import Counter
from scipy import stats
import numpy as np

# ============================================================
# 10^9 范围 Top 20 极端案例
# ============================================================
EXTREME_CASES = [
    839327145, 993795651, 918952095, 604398963, 753327151,
    172376627, 870643567, 240154767, 609455417, 316725197,
    400751965, 259528955, 351436111, 92502777, 693463677,
    586691349, 430374095, 553170469, 377140349, 315749645
]

# ============================================================
# 工具函数
# ============================================================

def floor_sqrt_parity(n):
    """计算 floor(sqrt(n)) 并返回 (值, 是否为奇数)"""
    s = int(isqrt(mpz(n)))
    return s, (s % 2 == 1)

def mod_analysis(n):
    """返回 n mod 4, n mod 8, n mod 3"""
    return n % 4, n % 8, n % 3

def consecutive_odd_steps(n):
    """
    从 n 开始，连续执行 Juggler 奇数步 floor(n^(3/2))，
    直到结果是偶数为止。返回连续奇数步数。
    n 本身必须是奇数才开始计数。
    """
    x = mpz(n)
    steps = 0
    while x % 2 == 1:
        # 奇数步: floor(x^(3/2)) = floor(sqrt(x^3)) = x * floor(sqrt(x)) 的修正版
        # 精确计算: floor(x^(3/2)) = isqrt(x**3)
        x = isqrt(x ** 3)
        steps += 1
        # 安全阀：防止数字爆炸导致计算不终止
        if x.bit_length() > 10_000_000:
            break
    return steps

def factorize(n):
    """素因子分解，返回 {素数: 指数} 字典"""
    factors = {}
    x = mpz(n)
    d = mpz(2)
    while d * d <= x:
        while x % d == 0:
            factors[int(d)] = factors.get(int(d), 0) + 1
            x //= d
        d += 1
    if x > 1:
        factors[int(x)] = factors.get(int(x), 0) + 1
    return factors

def analyze_single(n):
    """对单个值做完整分析"""
    sqrt_val, sqrt_is_odd = floor_sqrt_parity(n)
    m4, m8, m3 = mod_analysis(n)
    odd_steps = consecutive_odd_steps(n)
    factors = factorize(n)
    return {
        'n': n,
        'floor_sqrt': sqrt_val,
        'sqrt_is_odd': sqrt_is_odd,
        'mod4': m4,
        'mod8': m8,
        'mod3': m3,
        'consecutive_odd_steps': odd_steps,
        'factorization': factors,
    }

def format_factors(fdict):
    """格式化素因子分解"""
    parts = []
    for p in sorted(fdict.keys()):
        e = fdict[p]
        if e == 1:
            parts.append(str(p))
        else:
            parts.append(f"{p}^{e}")
    return " * ".join(parts)

# ============================================================
# 主分析
# ============================================================

def main():
    random.seed(42)
    output_lines = []

    def log(msg=""):
        print(msg)
        output_lines.append(msg)

    log("=" * 80)
    log("连续奇数步富集效应验证 — 10^9 范围 Top 20 极端案例")
    log("=" * 80)
    log()

    # ----------------------------------------------------------
    # 第一部分：极端案例逐个分析
    # ----------------------------------------------------------
    log("=" * 80)
    log("第一部分：极端案例详细分析")
    log("=" * 80)
    log()

    extreme_results = []
    for i, n in enumerate(EXTREME_CASES):
        t0 = time.time()
        res = analyze_single(n)
        elapsed = time.time() - t0
        extreme_results.append(res)

        log(f"[{i+1:2d}] n = {n}")
        log(f"     floor(sqrt(n)) = {res['floor_sqrt']}  "
            f"{'[奇数]' if res['sqrt_is_odd'] else '[偶数]'}")
        log(f"     n mod 4 = {res['mod4']}, n mod 8 = {res['mod8']}, n mod 3 = {res['mod3']}")
        log(f"     连续奇数步数 = {res['consecutive_odd_steps']}")
        log(f"     素因子分解: {format_factors(res['factorization'])}")
        log(f"     耗时: {elapsed:.3f}s")
        log()

    # ----------------------------------------------------------
    # 第二部分：对照组（1000 个随机奇数）
    # ----------------------------------------------------------
    log("=" * 80)
    log("第二部分：对照组分析（1000 个随机奇数，范围 [10^8, 10^9]）")
    log("=" * 80)
    log()

    control_numbers = []
    while len(control_numbers) < 1000:
        r = random.randint(10**8, 10**9)
        if r % 2 == 1:
            control_numbers.append(r)

    t0 = time.time()
    control_results = []
    for i, n in enumerate(control_numbers):
        res = analyze_single(n)
        control_results.append(res)
        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            log(f"  对照组进度: {i+1}/1000  (已用 {elapsed:.1f}s)")

    total_control_time = time.time() - t0
    log(f"  对照组分析完成，总耗时: {total_control_time:.1f}s")
    log()

    # ----------------------------------------------------------
    # 第三部分：统计比较
    # ----------------------------------------------------------
    log("=" * 80)
    log("第三部分：统计比较")
    log("=" * 80)
    log()

    # 3.1 floor(sqrt(n)) 奇数比例
    extreme_sqrt_odd = sum(1 for r in extreme_results if r['sqrt_is_odd'])
    extreme_sqrt_total = len(extreme_results)
    extreme_sqrt_ratio = extreme_sqrt_odd / extreme_sqrt_total

    control_sqrt_odd = sum(1 for r in control_results if r['sqrt_is_odd'])
    control_sqrt_total = len(control_results)
    control_sqrt_ratio = control_sqrt_odd / control_sqrt_total

    log("--- 3.1 floor(sqrt(n)) 奇数比例 ---")
    log(f"  极端组: {extreme_sqrt_odd}/{extreme_sqrt_total} = {extreme_sqrt_ratio:.4f} ({extreme_sqrt_ratio*100:.2f}%)")
    log(f"  对照组: {control_sqrt_odd}/{control_sqrt_total} = {control_sqrt_ratio:.4f} ({control_sqrt_ratio*100:.2f}%)")
    log()

    # Fisher 精确检验 (2x2 列联表)
    # [[extreme_odd, extreme_even], [control_odd, control_even]]
    table = [
        [extreme_sqrt_odd, extreme_sqrt_total - extreme_sqrt_odd],
        [control_sqrt_odd, control_sqrt_total - control_sqrt_odd]
    ]
    odds_ratio, fisher_p = stats.fisher_exact(table, alternative='greater')
    log(f"  Fisher 精确检验 (单侧，极端组 > 对照组):")
    log(f"    Odds ratio = {odds_ratio:.4f}")
    log(f"    p-value    = {fisher_p:.6e}")
    log()

    # 卡方检验
    chi2, chi2_p, dof, expected = stats.chi2_contingency([table[0], table[1]])
    log(f"  卡方检验:")
    log(f"    chi2 = {chi2:.4f}, p = {chi2_p:.6e}, dof = {dof}")
    log()

    # 3.2 连续奇数步数分布
    extreme_steps = [r['consecutive_odd_steps'] for r in extreme_results]
    control_steps = [r['consecutive_odd_steps'] for r in control_results]

    log("--- 3.2 连续奇数步数分布 ---")
    log(f"  极端组: mean={np.mean(extreme_steps):.4f}, median={np.median(extreme_steps):.1f}, "
        f"max={max(extreme_steps)}, min={min(extreme_steps)}")
    log(f"  对照组: mean={np.mean(control_steps):.4f}, median={np.median(control_steps):.1f}, "
        f"max={max(control_steps)}, min={min(control_steps)}")
    log()

    log(f"  极端组步数分布: {dict(sorted(Counter(extreme_steps).items()))}")
    log(f"  对照组步数分布: {dict(sorted(Counter(control_steps).items()))}")
    log()

    # Mann-Whitney U 检验
    if len(set(extreme_steps)) > 1 or len(set(control_steps)) > 1:
        u_stat, mwu_p = stats.mannwhitneyu(extreme_steps, control_steps, alternative='greater')
        log(f"  Mann-Whitney U 检验 (极端组步数 > 对照组):")
        log(f"    U = {u_stat:.1f}, p = {mwu_p:.6e}")
    else:
        log(f"  Mann-Whitney U 检验: 数据方差不足，跳过")
    log()

    # 3.3 模运算分布
    log("--- 3.3 模运算分布 ---")
    for mod_key, mod_name in [('mod4', 'mod 4'), ('mod8', 'mod 8'), ('mod3', 'mod 3')]:
        extreme_mod = Counter(r[mod_key] for r in extreme_results)
        control_mod = Counter(r[mod_key] for r in control_results)
        log(f"  {mod_name}:")
        log(f"    极端组: {dict(sorted(extreme_mod.items()))}")
        log(f"    对照组: {dict(sorted(control_mod.items()))}")
    log()

    # 3.4 素因子数量分析
    extreme_num_factors = [sum(r['factorization'].values()) for r in extreme_results]
    control_num_factors = [sum(r['factorization'].values()) for r in control_results]

    log("--- 3.4 素因子数量（含重数）---")
    log(f"  极端组: mean={np.mean(extreme_num_factors):.2f}, "
        f"median={np.median(extreme_num_factors):.1f}")
    log(f"  对照组: mean={np.mean(control_num_factors):.2f}, "
        f"median={np.median(control_num_factors):.1f}")
    log()

    # 不同素因子个数
    extreme_distinct_factors = [len(r['factorization']) for r in extreme_results]
    control_distinct_factors = [len(r['factorization']) for r in control_results]

    log("--- 3.5 不同素因子个数 ---")
    log(f"  极端组: mean={np.mean(extreme_distinct_factors):.2f}, "
        f"median={np.median(extreme_distinct_factors):.1f}")
    log(f"  对照组: mean={np.mean(control_distinct_factors):.2f}, "
        f"median={np.median(control_distinct_factors):.1f}")
    log()

    # ----------------------------------------------------------
    # 第四部分：与 10^8 结果的纵向比较
    # ----------------------------------------------------------
    log("=" * 80)
    log("第四部分：与 10^8 结果的纵向比较")
    log("=" * 80)
    log()
    log(f"  10^8 范围极端案例 floor(sqrt(n)) 奇数比例: ~53.26% (已知)")
    log(f"  10^9 范围极端案例 floor(sqrt(n)) 奇数比例: {extreme_sqrt_ratio*100:.2f}%")
    log(f"  10^9 范围随机对照 floor(sqrt(n)) 奇数比例: {control_sqrt_ratio*100:.2f}%")
    log()
    if extreme_sqrt_ratio > 0.5:
        log("  结论：富集效应在 10^9 范围仍然存在。")
    else:
        log("  结论：在 Top 20 样本量下未观测到显著富集效应。")
    log()

    # ----------------------------------------------------------
    # 第五部分：总结
    # ----------------------------------------------------------
    log("=" * 80)
    log("第五部分：总结")
    log("=" * 80)
    log()
    log(f"  1. 极端组 floor(sqrt(n)) 奇数比例 = {extreme_sqrt_ratio*100:.2f}% "
        f"(vs 对照组 {control_sqrt_ratio*100:.2f}%)")
    log(f"  2. Fisher 精确检验 p-value = {fisher_p:.6e}")

    if fisher_p < 0.05:
        log(f"     => 在 alpha=0.05 水平下显著，富集效应成立")
    else:
        log(f"     => 在 alpha=0.05 水平下不显著 (样本量仅 20)")
        log(f"     注意：样本量小 (n=20)，统计功效有限")

    log(f"  3. 连续奇数步数: 极端组 mean={np.mean(extreme_steps):.2f} "
        f"vs 对照组 mean={np.mean(control_steps):.2f}")
    log()

    # 保存结果
    outdir = "/Users/otis/Desktop/数学研究项目/juggler/results"
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "odd_step_10e9.txt")
    with open(outpath, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))
    print(f"\n结果已保存至: {outpath}")

if __name__ == "__main__":
    main()
