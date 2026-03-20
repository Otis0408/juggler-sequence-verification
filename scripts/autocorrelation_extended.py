"""
Juggler 序列后峰奇偶序列的扩展自相关分析 (200+ 案例)

从 verification_100000000.json 的 extreme_cases 中筛选 max_digits > 100000
且 reached_1 = True 的案例，计算后峰阶段奇偶序列的 ACF。

使用 multiprocessing 并行处理，14 核，单案例超时 60 秒。
"""

import json
import time
import sys
import os
import signal
import multiprocessing as mp
from functools import partial

import gmpy2
from gmpy2 import mpz, isqrt, num_digits
import numpy as np
from scipy.stats import ttest_1samp


# ============================================================
# 1. Juggler 序列计算
# ============================================================

def juggler_parity_and_digits(n):
    """
    计算 Juggler 序列，记录每步的奇偶性和十进制位数。
    odd -> floor(a^(3/2)) = isqrt(a*a*a)
    返回: (parities, digit_counts)
    """
    a = mpz(n)
    parities = []
    digit_counts = []

    while True:
        p = int(a % 2)
        d = int(num_digits(a, 10))
        parities.append(p)
        digit_counts.append(d)

        if a == 1:
            break

        if p == 0:
            a = isqrt(a)
        else:
            a = isqrt(a * a * a)

    return parities, digit_counts


def extract_post_peak_parity(parities, digit_counts):
    """
    提取峰值之后每一步值的奇偶性。
    返回: (peak_index, peak_digits, parity_sequence)
    """
    peak_idx = int(np.argmax(digit_counts))
    peak_digits = digit_counts[peak_idx]
    post_peak_parity = parities[peak_idx + 1:]
    return peak_idx, peak_digits, post_peak_parity


# ============================================================
# 2. ACF 计算
# ============================================================

def acf(series, max_lag=10):
    """
    计算自相关函数 ACF(k) = Cov(X_t, X_{t+k}) / Var(X_t)
    """
    x = np.array(series, dtype=float)
    n = len(x)
    mean_x = np.mean(x)
    var_x = np.var(x)
    if var_x == 0:
        return np.zeros(max_lag)

    result = []
    for k in range(1, max_lag + 1):
        if k >= n:
            result.append(0.0)
            continue
        cov_k = np.mean((x[:n-k] - mean_x) * (x[k:] - mean_x))
        result.append(cov_k / var_x)
    return np.array(result)


def bartlett_ci(n, confidence=0.95):
    """IID 序列的 ACF 95% 置信区间: +/- 1.96 / sqrt(n)"""
    from scipy.stats import norm
    z = norm.ppf(1 - (1 - confidence) / 2)
    return z / np.sqrt(n)


# ============================================================
# 3. 单案例处理函数 (用于 multiprocessing)
# ============================================================

def process_single_case(case_info, max_lag=10):
    """
    处理单个案例: 计算 Juggler 序列，提取后峰奇偶性，计算 ACF。
    返回结果字典或 None（失败/序列太短）。
    """
    n_val = case_info['n']
    expected_max_digits = case_info['max_digits']

    try:
        t0 = time.time()
        parities, digit_counts = juggler_parity_and_digits(n_val)
        elapsed = time.time() - t0

        peak_idx, peak_digits, parity = extract_post_peak_parity(parities, digit_counts)

        if len(parity) < 20:
            return None

        n_odd = sum(parity)
        n_even = len(parity) - n_odd
        p_even = n_even / len(parity)

        acf_vals = acf(parity, max_lag)
        ci = bartlett_ci(len(parity))

        # 转移概率
        counts = np.zeros((2, 2), dtype=int)
        for i in range(len(parity) - 1):
            counts[parity[i]][parity[i+1]] += 1
        probs = np.zeros((2, 2))
        for i in range(2):
            row_sum = counts[i].sum()
            if row_sum > 0:
                probs[i] = counts[i] / row_sum

        return {
            'n': n_val,
            'max_digits': expected_max_digits,
            'total_steps': len(parities),
            'peak_step': peak_idx,
            'peak_digits': peak_digits,
            'post_peak_len': len(parity),
            'p_even': p_even,
            'acf': acf_vals.tolist(),
            'ci': ci,
            'transition_probs': probs.tolist(),
            'time': elapsed,
        }
    except Exception as e:
        return None


def worker_with_timeout(case_info, max_lag=10, timeout=60):
    """
    带超时的 worker: 在子进程中运行 process_single_case，超时返回 None。
    使用 mp.Pool 的 apply_async + timeout。
    """
    return process_single_case(case_info, max_lag)


# ============================================================
# 4. 主程序
# ============================================================

def main():
    MAX_LAG = 10
    TIMEOUT = 60  # 秒
    N_WORKERS = 14
    MIN_POST_PEAK = 20  # 后峰序列最短要求

    # 加载数据
    print("加载数据...", flush=True)
    data_path = "/Users/otis/Desktop/数学研究项目/juggler/results/verification_100000000.json"
    with open(data_path) as f:
        data = json.load(f)

    extreme_cases = data['extreme_cases']

    # 筛选: max_digits > 100000 且 reached_1 = True
    filtered = [c for c in extreme_cases
                if c.get('max_digits', 0) > 100000 and c.get('reached_1') == True]

    # 按 max_digits 排序（从小到大），优先计算快的
    filtered.sort(key=lambda c: c['max_digits'])

    print(f"筛选后案例数: {len(filtered)}", flush=True)
    print(f"max_digits 范围: {filtered[0]['max_digits']} - {filtered[-1]['max_digits']}", flush=True)
    print(f"使用 {N_WORKERS} 个工作进程, 超时 {TIMEOUT} 秒/案例", flush=True)
    print(flush=True)

    # 并行计算
    print("开始并行计算...", flush=True)
    t_start = time.time()

    results = []
    failed = 0
    timeout_count = 0

    # 使用 Pool + apply_async 实现超时控制
    pool = mp.Pool(processes=N_WORKERS)
    async_results = []

    for case in filtered:
        ar = pool.apply_async(worker_with_timeout, args=(case, MAX_LAG, TIMEOUT))
        async_results.append((case, ar))

    pool.close()

    for i, (case, ar) in enumerate(async_results):
        try:
            result = ar.get(timeout=TIMEOUT)
            if result is not None:
                results.append(result)
            else:
                failed += 1
        except mp.TimeoutError:
            timeout_count += 1
        except Exception as e:
            failed += 1

        # 进度报告
        if (i + 1) % 100 == 0 or i + 1 == len(filtered):
            elapsed = time.time() - t_start
            print(f"  进度: {i+1}/{len(filtered)}, "
                  f"成功: {len(results)}, 失败: {failed}, 超时: {timeout_count}, "
                  f"耗时: {elapsed:.1f}s", flush=True)

    pool.terminate()
    pool.join()

    total_time = time.time() - t_start
    print(f"\n计算完成: {len(results)} 个案例成功, {failed} 失败, {timeout_count} 超时", flush=True)
    print(f"总耗时: {total_time:.1f}s", flush=True)
    print(flush=True)

    if len(results) < 10:
        print("成功案例太少，无法进行有意义的统计分析。")
        return

    # ============================================================
    # 汇总分析
    # ============================================================

    output_lines = []
    def log(s=""):
        print(s)
        output_lines.append(s)

    log("=" * 78)
    log("Juggler 序列后峰奇偶序列的扩展自相关分析")
    log("=" * 78)
    log()
    log(f"数据源: verification_100000000.json extreme_cases")
    log(f"筛选条件: max_digits > 100,000 且 reached_1 = True")
    log(f"总筛选案例: {len(filtered)}")
    log(f"成功计算: {len(results)}")
    log(f"失败/跳过: {failed}, 超时: {timeout_count}")
    log(f"总计算时间: {total_time:.1f}s")
    log(f"并行工作进程: {N_WORKERS}")
    log()

    # 基本统计
    n_cases = len(results)
    post_peak_lens = [r['post_peak_len'] for r in results]
    p_evens = [r['p_even'] for r in results]
    max_digits_list = [r['max_digits'] for r in results]

    log("=" * 78)
    log("1. 基本统计")
    log("=" * 78)
    log()
    log(f"  案例数: {n_cases}")
    log(f"  max_digits 范围: {min(max_digits_list)} - {max(max_digits_list)}")
    log(f"  后峰序列长度: 最小={min(post_peak_lens)}, 最大={max(post_peak_lens)}, "
        f"中位数={np.median(post_peak_lens):.0f}, 均值={np.mean(post_peak_lens):.1f}")
    log(f"  p_even: 均值={np.mean(p_evens):.4f}, 中位数={np.median(p_evens):.4f}, "
        f"标准差={np.std(p_evens):.4f}")
    log(f"  p_even 范围: {min(p_evens):.4f} - {max(p_evens):.4f}")
    log()

    # ============================================================
    # ACF 分析
    # ============================================================

    all_acfs = np.array([r['acf'] for r in results])  # shape: (n_cases, MAX_LAG)

    log("=" * 78)
    log("2. 各 Lag 的 ACF 汇总统计")
    log("=" * 78)
    log()
    log(f"  {'Lag':>5}  {'均值':>10}  {'中位数':>10}  {'标准差':>10}  "
        f"{'最小值':>10}  {'最大值':>10}  {'>0 占比':>10}")
    log(f"  {'-'*5}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")

    for k in range(MAX_LAG):
        lag = k + 1
        vals = all_acfs[:, k]
        mean_v = np.mean(vals)
        median_v = np.median(vals)
        std_v = np.std(vals)
        min_v = np.min(vals)
        max_v = np.max(vals)
        pos_frac = np.mean(vals > 0)
        log(f"  {lag:>5}  {mean_v:>+10.6f}  {median_v:>+10.6f}  {std_v:>10.6f}  "
            f"{min_v:>+10.6f}  {max_v:>+10.6f}  {pos_frac:>10.4f}")

    log()

    # ============================================================
    # t 检验: 各 lag 的 ACF 是否显著不为 0
    # ============================================================

    log("=" * 78)
    log("3. 单样本 t 检验 (H0: mean ACF = 0)")
    log("=" * 78)
    log()
    log(f"  {'Lag':>5}  {'mean ACF':>10}  {'t-stat':>10}  {'p-value':>12}  {'显著?':>8}  "
        f"{'95% CI':>24}")
    log(f"  {'-'*5}  {'-'*10}  {'-'*10}  {'-'*12}  {'-'*8}  {'-'*24}")

    n_significant_lags = 0
    for k in range(MAX_LAG):
        lag = k + 1
        vals = all_acfs[:, k]
        t_stat, p_val = ttest_1samp(vals, 0)
        se = np.std(vals, ddof=1) / np.sqrt(n_cases)
        ci_lo = np.mean(vals) - 1.96 * se
        ci_hi = np.mean(vals) + 1.96 * se

        if p_val < 0.001:
            sig = "***"
            n_significant_lags += 1
        elif p_val < 0.01:
            sig = "**"
            n_significant_lags += 1
        elif p_val < 0.05:
            sig = "*"
            n_significant_lags += 1
        else:
            sig = ""

        ci_str = f"[{ci_lo:+.6f}, {ci_hi:+.6f}]"
        log(f"  {lag:>5}  {np.mean(vals):>+10.6f}  {t_stat:>10.4f}  {p_val:>12.6e}  "
            f"{sig:>8}  {ci_str:>24}")

    log()
    log(f"  Bonferroni 校正阈值 (alpha=0.05/{MAX_LAG}): {0.05/MAX_LAG:.4f}")

    # Bonferroni 校正后的显著 lag 数
    n_bonf_sig = 0
    for k in range(MAX_LAG):
        vals = all_acfs[:, k]
        _, p_val = ttest_1samp(vals, 0)
        if p_val < 0.05 / MAX_LAG:
            n_bonf_sig += 1
    log(f"  未校正显著 lag 数: {n_significant_lags}/{MAX_LAG}")
    log(f"  Bonferroni 校正后显著 lag 数: {n_bonf_sig}/{MAX_LAG}")
    log()

    # ============================================================
    # Lag-1 ACF 深入分析
    # ============================================================

    log("=" * 78)
    log("4. Lag-1 ACF 深入分析")
    log("=" * 78)
    log()

    lag1_vals = all_acfs[:, 0]
    t_stat_1, p_val_1 = ttest_1samp(lag1_vals, 0)
    se_1 = np.std(lag1_vals, ddof=1) / np.sqrt(n_cases)

    log(f"  样本量: {n_cases}")
    log(f"  Lag-1 ACF 均值: {np.mean(lag1_vals):+.6f}")
    log(f"  Lag-1 ACF 中位数: {np.median(lag1_vals):+.6f}")
    log(f"  Lag-1 ACF 标准差: {np.std(lag1_vals, ddof=1):.6f}")
    log(f"  标准误差: {se_1:.6f}")
    log(f"  t 统计量: {t_stat_1:.4f}")
    log(f"  p 值: {p_val_1:.6e}")
    log(f"  95% CI: [{np.mean(lag1_vals) - 1.96*se_1:+.6f}, "
        f"{np.mean(lag1_vals) + 1.96*se_1:+.6f}]")
    log()

    if p_val_1 < 0.05:
        if np.mean(lag1_vals) > 0:
            log(f"  结论: 拒绝 H0。Lag-1 ACF 显著为正 (p = {p_val_1:.6e})。")
            log(f"  解释: 后峰奇偶序列存在正的 lag-1 自相关 (聚集倾向)。")
        else:
            log(f"  结论: 拒绝 H0。Lag-1 ACF 显著为负 (p = {p_val_1:.6e})。")
            log(f"  解释: 后峰奇偶序列存在负的 lag-1 自相关 (交替倾向)。")
    else:
        log(f"  结论: 未能拒绝 H0 (p = {p_val_1:.6e})。")
        log(f"  解释: Lag-1 ACF 与零无显著差异，IID 假设在 lag-1 上成立。")
    log()

    # Lag-1 ACF 分布统计
    log(f"  Lag-1 ACF 分布:")
    pcts = [5, 10, 25, 50, 75, 90, 95]
    percentiles = np.percentile(lag1_vals, pcts)
    for p, v in zip(pcts, percentiles):
        log(f"    {p:>3}th percentile: {v:+.6f}")
    log()

    # ============================================================
    # 与 IID Bernoulli 零假设对比
    # ============================================================

    log("=" * 78)
    log("5. 与 IID Bernoulli(p) 零假设对比")
    log("=" * 78)
    log()

    log("零假设: 后峰奇偶序列是 IID Bernoulli(p), p = p_even")
    log("H0 下: 对所有 lag > 0, E[ACF(k)] = 0")
    log("H0 下: ACF(k) ~ N(0, 1/n), n = 后峰序列长度")
    log()

    # 对每个案例的每个 lag 检查个体显著性
    sig_counts = np.zeros(MAX_LAG)
    for r in results:
        ci_r = r['ci']
        for k in range(MAX_LAG):
            if abs(r['acf'][k]) > ci_r:
                sig_counts[k] += 1

    log("  各 lag 在个体案例中显著 (|ACF| > 1.96/sqrt(n)) 的比例:")
    log(f"  {'Lag':>5}  {'显著案例数':>10}  {'比例':>8}  {'期望(5%)':>8}  bar")
    log(f"  {'-'*5}  {'-'*10}  {'-'*8}  {'-'*8}  {'-'*30}")
    for k in range(MAX_LAG):
        lag = k + 1
        cnt = int(sig_counts[k])
        frac = cnt / n_cases
        expected = 0.05 * n_cases
        bar_len = int(frac * 100)
        bar = "#" * min(bar_len, 30)
        log(f"  {lag:>5}  {cnt:>10}  {frac:>8.4f}  {expected:>8.1f}  {bar}")

    total_sig = int(np.sum(sig_counts))
    total_tests = n_cases * MAX_LAG
    expected_total = 0.05 * total_tests
    log()
    log(f"  总显著次数: {total_sig} / {total_tests}")
    log(f"  IID 期望: {expected_total:.1f}")
    log(f"  比值 (实际/期望): {total_sig / expected_total:.2f}x")

    # 二项分布检验: 显著比例是否 > 5%
    from scipy.stats import binomtest
    binom_result = binomtest(total_sig, total_tests, 0.05, alternative='greater')
    binom_p = binom_result.pvalue

    log(f"  二项检验 (H0: 显著比例=5%): p = {binom_p:.6e}")
    if binom_p < 0.05:
        log(f"  -> 显著比例超出 5%，拒绝 IID 零假设。")
    else:
        log(f"  -> 显著比例与 5% 无显著差异，与 IID 一致。")
    log()

    # ============================================================
    # 转移概率分析
    # ============================================================

    log("=" * 78)
    log("6. 转移概率矩阵汇总")
    log("=" * 78)
    log()

    all_trans = np.array([r['transition_probs'] for r in results])
    avg_trans = np.mean(all_trans, axis=0)
    std_trans = np.std(all_trans, axis=0)

    avg_p_even = np.mean(p_evens)

    log(f"  平均转移概率矩阵:")
    log(f"           to Even         to Odd")
    log(f"    Even:  {avg_trans[0][0]:.4f} +/- {std_trans[0][0]:.4f}   "
        f"{avg_trans[0][1]:.4f} +/- {std_trans[0][1]:.4f}")
    log(f"    Odd:   {avg_trans[1][0]:.4f} +/- {std_trans[1][0]:.4f}   "
        f"{avg_trans[1][1]:.4f} +/- {std_trans[1][1]:.4f}")
    log()
    log(f"  IID 预测: P(E|E) = P(E|O) = p_even = {avg_p_even:.4f}")
    log(f"  实际: P(E|E) = {avg_trans[0][0]:.4f}, P(E|O) = {avg_trans[1][0]:.4f}")
    log(f"  差异 P(E|E) - P(E|O) = {avg_trans[0][0] - avg_trans[1][0]:+.4f}")
    log()

    # t 检验: P(E|E) - P(E|O) 是否显著不为 0
    diff_trans = all_trans[:, 0, 0] - all_trans[:, 1, 0]
    t_trans, p_trans = ttest_1samp(diff_trans, 0)
    log(f"  P(E|E) - P(E|O) 的 t 检验:")
    log(f"    均值差异: {np.mean(diff_trans):+.6f}")
    log(f"    t = {t_trans:.4f}, p = {p_trans:.6e}")
    if p_trans < 0.05:
        if np.mean(diff_trans) > 0:
            log(f"    -> 显著正差异: 偶数后更可能跟偶数 (聚集效应)")
        else:
            log(f"    -> 显著负差异: 偶数后更可能跟奇数 (交替效应)")
    else:
        log(f"    -> 差异不显著: 与 IID 一致")
    log()

    # ============================================================
    # 按 max_digits 分层分析
    # ============================================================

    log("=" * 78)
    log("7. 按 max_digits 分层的 Lag-1 ACF")
    log("=" * 78)
    log()

    strata = [
        (100000, 200000, "100K-200K"),
        (200000, 500000, "200K-500K"),
        (500000, 1000000, "500K-1M"),
        (1000000, 5000000, "1M-5M"),
        (5000000, 100000000, "5M+"),
    ]

    log(f"  {'层':>12}  {'n':>6}  {'mean lag-1':>12}  {'std':>10}  "
        f"{'t-stat':>8}  {'p-value':>12}  {'sig':>4}")
    log(f"  {'-'*12}  {'-'*6}  {'-'*12}  {'-'*10}  {'-'*8}  {'-'*12}  {'-'*4}")

    for lo, hi, label in strata:
        stratum = [r for r in results if lo <= r['max_digits'] < hi]
        if len(stratum) < 5:
            log(f"  {label:>12}  {len(stratum):>6}  (样本不足)")
            continue
        lag1_s = [r['acf'][0] for r in stratum]
        t_s, p_s = ttest_1samp(lag1_s, 0)
        sig_s = "***" if p_s < 0.001 else ("**" if p_s < 0.01 else ("*" if p_s < 0.05 else ""))
        log(f"  {label:>12}  {len(stratum):>6}  {np.mean(lag1_s):>+12.6f}  "
            f"{np.std(lag1_s, ddof=1):>10.6f}  {t_s:>8.4f}  {p_s:>12.6e}  {sig_s:>4}")

    log()

    # ============================================================
    # 效应量 (Cohen's d)
    # ============================================================

    log("=" * 78)
    log("8. 效应量分析")
    log("=" * 78)
    log()

    for k in range(MAX_LAG):
        lag = k + 1
        vals = all_acfs[:, k]
        cohens_d = np.mean(vals) / np.std(vals, ddof=1)
        effect_size = "negligible" if abs(cohens_d) < 0.2 else \
                      ("small" if abs(cohens_d) < 0.5 else \
                       ("medium" if abs(cohens_d) < 0.8 else "large"))
        if k < 5 or abs(cohens_d) >= 0.2:  # 只打印前5个和效应量>=0.2的
            log(f"  Lag {lag}: Cohen's d = {cohens_d:+.4f} ({effect_size})")

    log()

    # ============================================================
    # 综合结论
    # ============================================================

    log("=" * 78)
    log("9. 综合结论")
    log("=" * 78)
    log()

    mean_lag1 = np.mean(lag1_vals)
    log(f"  1. 分析了 {n_cases} 个案例 (max_digits > 100,000)。")
    log(f"     后峰序列平均长度: {np.mean(post_peak_lens):.1f} 步")
    log()
    log(f"  2. 平均偶数步占比: {avg_p_even:.4f} (~{avg_p_even*100:.1f}%)")
    log()
    log(f"  3. Lag-1 ACF:")
    log(f"     均值 = {mean_lag1:+.6f}")
    log(f"     t = {t_stat_1:.4f}, p = {p_val_1:.6e}")
    if p_val_1 < 0.05:
        log(f"     -> 在 {n_cases} 个案例上，lag-1 ACF 显著不为零。")
    else:
        log(f"     -> 在 {n_cases} 个案例上，lag-1 ACF 未达显著水平。")
    log()

    log(f"  4. 跨所有 lag 的 t 检验显著数: {n_significant_lags}/{MAX_LAG}")
    log(f"     Bonferroni 校正后: {n_bonf_sig}/{MAX_LAG}")
    log()

    log(f"  5. IID 零假设:")
    if total_sig / expected_total > 1.5 and binom_p < 0.05:
        log(f"     个体显著比例 = {total_sig/total_tests:.4f} (期望 0.05)")
        log(f"     -> 存在系统性偏离 IID，但效应量可能很小。")
    else:
        log(f"     个体显著比例 = {total_sig/total_tests:.4f} (期望 0.05)")
        log(f"     -> 与 IID 零假设基本一致。")
    log()

    log(f"  6. 对 lambda 推导的影响:")
    cohens_d_1 = np.mean(lag1_vals) / np.std(lag1_vals, ddof=1) if np.std(lag1_vals, ddof=1) > 0 else 0
    if abs(cohens_d_1) < 0.2:
        log(f"     Cohen's d (lag-1) = {cohens_d_1:+.4f} (negligible effect)")
        log(f"     IID Bernoulli 模型是合理的近似。")
        log(f"     lambda ~ 0.153 的推导不受显著影响。")
    elif abs(cohens_d_1) < 0.5:
        log(f"     Cohen's d (lag-1) = {cohens_d_1:+.4f} (small effect)")
        log(f"     存在弱的自相关结构，但对 lambda 的影响很小。")
        log(f"     IID 近似仍然合理，但存在高阶修正。")
    else:
        log(f"     Cohen's d (lag-1) = {cohens_d_1:+.4f} (medium/large effect)")
        log(f"     自相关结构不可忽略，IID 假设可能需要修正。")
    log()
    log("=" * 78)

    # 保存结果
    outpath = "/Users/otis/Desktop/数学研究项目/juggler/results/autocorrelation_extended.txt"
    with open(outpath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(output_lines))
    print(f"\n结果已保存到: {outpath}")


if __name__ == "__main__":
    main()
