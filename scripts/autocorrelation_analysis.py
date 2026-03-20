"""
Juggler 序列后峰奇偶序列的自相关分析

分析峰值后衰减阶段奇偶步骤之间的自相关性，
检验是否存在聚集倾向（连续偶数步或连续奇数步）。

Juggler 序列定义:
  a_{n+1} = floor(a_n^{1/2})   if a_n is even
  a_{n+1} = floor(a_n^{3/2})   if a_n is odd
"""

import gmpy2
import numpy as np
from gmpy2 import mpz, isqrt, num_digits
import time
import sys

# ============================================================
# 1. 计算 Juggler 序列：只记录奇偶性和位数
# ============================================================

def juggler_parity_and_digits(n):
    """
    计算 Juggler 序列，只记录每步的奇偶性和十进制位数。
    使用正确公式: odd -> floor(a^(3/2)) = isqrt(a^3) = isqrt(a*a*a)
    返回: (parities, digit_counts)
    """
    a = mpz(n)
    parities = []
    digit_counts = []
    step = 0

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
            a = isqrt(a * a * a)  # floor(a^(3/2))

        step += 1
        if step % 50 == 0:
            cur_d = int(num_digits(a, 10))
            print(f"    step {step}, digits = {cur_d}", flush=True)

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
# 2. 计算自相关函数 (ACF)
# ============================================================

def acf(series, max_lag=20):
    """
    计算自相关函数。
    ACF(k) = Cov(X_t, X_{t+k}) / Var(X_t)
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


# ============================================================
# 3. 显著性检验
# ============================================================

def bartlett_ci(n, confidence=0.95):
    """
    IID 序列的 ACF 95% 置信区间。
    ACF(k) ~ N(0, 1/n), 95% CI = +/- 1.96 / sqrt(n)
    """
    from scipy.stats import norm
    z = norm.ppf(1 - (1 - confidence) / 2)
    return z / np.sqrt(n)


# ============================================================
# 4. 指数衰减拟合
# ============================================================

def fit_exponential_decay(acf_values, lags):
    """
    拟合 |ACF(k)| = A * exp(-alpha * k)
    返回 (A, alpha, r_squared)
    """
    mask = np.abs(acf_values) > 0.005
    if np.sum(mask) < 3:
        return None, None, None

    valid_lags = lags[mask]
    valid_vals = np.abs(acf_values[mask])

    try:
        log_vals = np.log(valid_vals)
        coeffs = np.polyfit(valid_lags, log_vals, 1)
        alpha = -coeffs[0]
        A = np.exp(coeffs[1])

        predicted = coeffs[0] * valid_lags + coeffs[1]
        ss_res = np.sum((log_vals - predicted) ** 2)
        ss_tot = np.sum((log_vals - np.mean(log_vals)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        return A, alpha, r_squared
    except Exception:
        return None, None, None


# ============================================================
# 5. 转移概率矩阵
# ============================================================

def transition_matrix(parity_seq):
    """
    计算 2x2 转移概率矩阵。
    P[i][j] = P(X_{t+1} = j | X_t = i)
    """
    counts = np.zeros((2, 2), dtype=int)
    for i in range(len(parity_seq) - 1):
        counts[parity_seq[i]][parity_seq[i+1]] += 1

    probs = np.zeros((2, 2))
    for i in range(2):
        row_sum = counts[i].sum()
        if row_sum > 0:
            probs[i] = counts[i] / row_sum
    return counts, probs


# ============================================================
# 主程序
# ============================================================

def main():
    test_values = [48443, 275485, 2264915, 8258147, 7110201]
    max_lag = 20
    results = []
    all_acfs = []
    all_parities = []

    output_lines = []
    def log(s=""):
        print(s)
        output_lines.append(s)

    log("=" * 78)
    log("Juggler 序列后峰奇偶序列的自相关分析")
    log("=" * 78)
    log()
    log("公式: a_{n+1} = floor(a_n^{1/2}) if even, floor(a_n^{3/2}) if odd")
    log()

    for n_val in test_values:
        log(f"{'='*78}")
        log(f"起始值 n = {n_val}")
        log(f"{'='*78}")

        t0 = time.time()
        parities, digit_counts = juggler_parity_and_digits(n_val)
        elapsed = time.time() - t0
        log(f"  序列长度: {len(parities)} 步 (计算耗时: {elapsed:.2f}s)")

        peak_idx, peak_digits, parity = extract_post_peak_parity(parities, digit_counts)
        log(f"  峰值位置: 第 {peak_idx} 步, 峰值位数: {peak_digits}")
        log(f"  后峰序列长度: {len(parity)}")

        if len(parity) < 5:
            log(f"  后峰序列太短，跳过")
            log()
            continue

        all_parities.append(parity)

        # 统计奇偶比例
        n_odd = sum(parity)
        n_even = len(parity) - n_odd
        p_even = n_even / len(parity)
        p_odd = n_odd / len(parity)
        log(f"  偶数步: {n_even} ({p_even:.4f}), 奇数步: {n_odd} ({p_odd:.4f})")

        # 计算 ACF
        acf_vals = acf(parity, max_lag)
        all_acfs.append(acf_vals)

        # 显著性边界
        ci = bartlett_ci(len(parity))

        log(f"  95% 置信区间边界: +/- {ci:.4f}")
        log()
        log(f"  {'Lag':>5}  {'ACF':>10}  {'显著?':>6}  备注")
        log(f"  {'-'*5}  {'-'*10}  {'-'*6}  {'-'*20}")

        for k in range(max_lag):
            lag = k + 1
            sig = "***" if abs(acf_vals[k]) > ci else ""
            note = ""
            if lag == 1:
                if acf_vals[k] > 0:
                    note = "正相关 -> 聚集倾向"
                elif acf_vals[k] < 0:
                    note = "负相关 -> 交替倾向"
            log(f"  {lag:>5}  {acf_vals[k]:>10.6f}  {sig:>6}  {note}")

        log()

        # 转移概率矩阵
        counts, probs = transition_matrix(parity)
        log(f"  转移概率矩阵 P(row -> col):")
        log(f"           to Even    to Odd")
        log(f"    Even:  {probs[0][0]:.4f}      {probs[0][1]:.4f}   (n={counts[0].sum()})")
        log(f"    Odd:   {probs[1][0]:.4f}      {probs[1][1]:.4f}   (n={counts[1].sum()})")
        log()

        # 分析连续出现的 runs
        runs = []
        current_val = parity[0]
        current_len = 1
        for i in range(1, len(parity)):
            if parity[i] == current_val:
                current_len += 1
            else:
                runs.append((current_val, current_len))
                current_val = parity[i]
                current_len = 1
        runs.append((current_val, current_len))

        even_runs = [r[1] for r in runs if r[0] == 0]
        odd_runs = [r[1] for r in runs if r[0] == 1]

        log(f"  连续偶数段: 平均长度 {np.mean(even_runs):.2f}, "
            f"最大 {max(even_runs)}, 段数 {len(even_runs)}")
        log(f"  连续奇数段: 平均长度 {np.mean(odd_runs):.2f}, "
            f"最大 {max(odd_runs)}, 段数 {len(odd_runs)}")

        # Run length distribution
        for label, rlist in [("偶数", even_runs), ("奇数", odd_runs)]:
            from collections import Counter
            c = Counter(rlist)
            dist_str = ", ".join([f"len={k}:{v}" for k, v in sorted(c.items())[:8]])
            log(f"  {label}段长度分布: {dist_str}")

        # 展示前 80 个奇偶步骤的 pattern
        display_len = min(80, len(parity))
        pattern_str = ''.join(['E' if p == 0 else 'O' for p in parity[:display_len]])
        log(f"  前 {display_len} 步 pattern: {pattern_str}")
        log()

        # 指数衰减拟合
        lags = np.arange(1, max_lag + 1)
        A, alpha, r2 = fit_exponential_decay(acf_vals, lags)
        if A is not None:
            log(f"  指数衰减拟合: |ACF(k)| ~ {A:.4f} * exp(-{alpha:.4f} * k)")
            log(f"  R^2 = {r2:.4f}")
            log(f"  衰减速率 alpha = {alpha:.4f} vs lambda = 0.153")
        else:
            log(f"  指数衰减拟合: 数据不足或不适合指数模型")
        log()

        results.append({
            'n': n_val,
            'seq_len': len(parities),
            'peak_idx': peak_idx,
            'peak_digits': peak_digits,
            'post_peak_len': len(parity),
            'p_even': p_even,
            'p_odd': p_odd,
            'acf': acf_vals,
            'ci': ci,
            'even_runs_mean': np.mean(even_runs),
            'odd_runs_mean': np.mean(odd_runs),
            'even_runs_max': max(even_runs),
            'odd_runs_max': max(odd_runs),
            'transition_probs': probs,
        })

    # ============================================================
    # 跨案例汇总
    # ============================================================
    log()
    log("=" * 78)
    log("跨案例汇总分析")
    log("=" * 78)
    log()

    n_cases = len(results)
    avg_acf = np.mean(all_acfs, axis=0)
    std_acf = np.std(all_acfs, axis=0)

    log(f"{'Lag':>5}  {'平均ACF':>10}  {'标准差':>10}  各案例ACF")
    log(f"{'-'*5}  {'-'*10}  {'-'*10}  {'-'*60}")

    for k in range(max_lag):
        lag = k + 1
        individual = "  ".join([f"{a[k]:+.4f}" for a in all_acfs])
        log(f"{lag:>5}  {avg_acf[k]:>10.6f}  {std_acf[k]:>10.6f}  {individual}")

    log()

    # 汇总统计
    avg_p_even = np.mean([r['p_even'] for r in results])
    avg_p_odd = np.mean([r['p_odd'] for r in results])
    avg_even_run = np.mean([r['even_runs_mean'] for r in results])
    avg_odd_run = np.mean([r['odd_runs_mean'] for r in results])

    log(f"平均偶数步占比: {avg_p_even:.4f}")
    log(f"平均奇数步占比: {avg_p_odd:.4f}")
    log(f"平均连续偶数段长度: {avg_even_run:.2f}")
    log(f"平均连续奇数段长度: {avg_odd_run:.2f}")
    log()

    # 平均转移概率
    avg_trans = np.mean([r['transition_probs'] for r in results], axis=0)
    log(f"平均转移概率矩阵:")
    log(f"         to Even    to Odd")
    log(f"  Even:  {avg_trans[0][0]:.4f}      {avg_trans[0][1]:.4f}")
    log(f"  Odd:   {avg_trans[1][0]:.4f}      {avg_trans[1][1]:.4f}")
    log()

    # ============================================================
    # 与 IID Bernoulli 对比
    # ============================================================
    log("=" * 78)
    log("与 IID Bernoulli(p) 对比")
    log("=" * 78)
    log()

    log("零假设: 后峰奇偶序列是 IID Bernoulli(p), p = 偶数步占比")
    log("H0 下，对所有 lag > 0，ACF(k) = 0")
    log("H0 下，转移概率 P(E|E) = P(E|O) = p_even, P(O|E) = P(O|O) = p_odd")
    log()

    # 对每个案例的每个 lag 检查显著性
    significant_count = np.zeros(max_lag)
    for r in results:
        for k in range(max_lag):
            if abs(r['acf'][k]) > r['ci']:
                significant_count[k] += 1

    log("各 lag 在各案例中显著 (p<0.05) 的次数:")
    for k in range(max_lag):
        lag = k + 1
        bar = "#" * int(significant_count[k])
        log(f"  lag {lag:>2}: {int(significant_count[k])}/{n_cases} {bar}")

    log()

    total_sig = int(np.sum(significant_count))
    expected_sig = 0.05 * n_cases * max_lag
    log(f"总显著次数: {total_sig} / {n_cases * max_lag} 次检验")
    log(f"IID 零假设下期望显著次数: {expected_sig:.1f}")
    if expected_sig > 0:
        log(f"比值: {total_sig / expected_sig:.2f}x")
    log()

    # t 检验
    from scipy.stats import ttest_1samp

    log(f"对 {n_cases} 个案例的 lag-1 ACF 做单样本 t 检验 (H0: mu = 0):")
    lag1_values = [r['acf'][0] for r in results]
    t_stat, p_val = ttest_1samp(lag1_values, 0)
    log(f"  lag-1 ACF values: {[f'{v:.6f}' for v in lag1_values]}")
    log(f"  mean = {np.mean(lag1_values):.6f}, std = {np.std(lag1_values, ddof=1):.6f}")
    log(f"  t = {t_stat:.4f}, p = {p_val:.6f}")
    log(f"  结论: {'拒绝零假设 (ACF != 0)' if p_val < 0.05 else '未能拒绝零假设'}")
    log()

    # 对所有 lag 做 t 检验
    log("各 lag 的 t 检验结果:")
    log(f"  {'lag':>5}  {'mean ACF':>10}  {'t-stat':>8}  {'p-value':>10}  {'显著?':>6}")
    log(f"  {'-'*5}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*6}")
    for k in range(max_lag):
        lag = k + 1
        vals = [r['acf'][k] for r in results]
        t, p = ttest_1samp(vals, 0)
        sig = "***" if p < 0.05 else ("*" if p < 0.10 else "")
        log(f"  {lag:>5}  {np.mean(vals):>10.6f}  {t:>8.4f}  {p:>10.6f}  {sig:>6}")
    log()

    # 转移概率与 IID 对比
    log("转移概率与 IID 对比:")
    log(f"  IID 预测: P(E|E) = P(E|O) = {avg_p_even:.4f}")
    log(f"  实际平均: P(E|E) = {avg_trans[0][0]:.4f}, P(E|O) = {avg_trans[1][0]:.4f}")
    log(f"  差异: P(E|E) - P(E|O) = {avg_trans[0][0] - avg_trans[1][0]:.4f}")
    if avg_trans[0][0] > avg_trans[1][0]:
        log("  -> 偶数后更可能跟偶数 (聚集效应)")
    elif avg_trans[0][0] < avg_trans[1][0]:
        log("  -> 偶数后更可能跟奇数 (交替效应)")
    log()

    # ============================================================
    # 讨论
    # ============================================================
    log("=" * 78)
    log("结果讨论与解释")
    log("=" * 78)
    log()

    mean_lag1 = np.mean(lag1_values)
    if mean_lag1 > 0:
        log("发现: 平均 lag-1 自相关为正")
        log()
        log("物理解释:")
        log("  正的 lag-1 ACF 意味着偶数步倾向于连续出现，奇数步也倾向于连续出现。")
        log("  这与 'staircase pattern' 一致：")
        log("  - 连续偶数步 = 连续取平方根 -> 快速衰减阶段")
        log("  - 连续奇数步 = 连续取 3/2 次方 -> 爆炸增长阶段")
        log()
        log("数学解释:")
        log("  偶数 a 取 floor(sqrt(a)):")
        log("    如果 a 是 4 的倍数，sqrt(a) = 2*sqrt(a/4)，结果为偶数的概率增大")
        log("    如果 a = 4k, floor(sqrt(4k)) = 2*floor(sqrt(k)) 或 2*floor(sqrt(k))+1")
        log("  奇数 a 取 floor(a^{3/2}):")
        log("    奇数的立方仍是奇数，但 floor(sqrt(odd^3)) 可能是偶数或奇数")
        log()
        log("对 lambda 的影响:")
        log("  如果步骤间存在正自相关（非 IID），那么：")
        log("  - 偶数步连续出现时，衰减速率局部接近 -log10(2) ~ -0.301（每步位数减半）")
        log("  - 奇数步连续出现时，衰减速率局部接近 +log10(sqrt(2)) ~ +0.150（位数增加50%）")
        log("  - IID 模型预测 lambda = p_even * log10(1/2) + p_odd * log10(sqrt(2)^3)")
        log("  - 正自相关不影响 lambda 的期望值，但增大路径方差")
        log(f"  - 实测平均 lag-1 ACF = {mean_lag1:.6f}")
    elif mean_lag1 < 0:
        log("发现: 平均 lag-1 自相关为负")
        log()
        log("物理解释:")
        log("  负的 lag-1 ACF 意味着奇偶步倾向于交替出现。")
        log("  偶数步后更可能跟奇数步，反之亦然。")
        log("  这使衰减路径更平滑、更规律。")
        log()
        log("数学解释:")
        log("  偶数 a 取 floor(sqrt(a)): 结果更可能是奇数")
        log("    因为大多数偶数不是 4 的倍数（偶数中约 50% 是 4 的倍数）")
        log("    floor(sqrt(even)) 对非 4 倍数的偶数，结果倾向于奇数")
        log("  奇数 a 取 floor(a^{3/2}): 结果更可能是偶数")
        log("    虽然 a^3 是奇数，但 sqrt(odd) 的整数部分可能是偶数")
        log()
        log("对 lambda 的影响:")
        log("  负自相关（交替倾向）使衰减路径更平滑。")
        log("  lambda ~ 0.153 的期望值不变（由 p_even 决定），")
        log("  但路径方差更小，实际衰减更接近期望值。")
        log("  这意味着：")
        log("  - IID 模型给出正确的 lambda 期望值")
        log("  - 但高估了路径间的方差")
        log("  - 极端衰减行为比 IID 预测的更少")
        log(f"  实测平均 lag-1 ACF = {mean_lag1:.6f}")
    else:
        log("发现: 平均 lag-1 自相关接近零")
        log("  奇偶步骤之间没有显著的自相关性，IID 模型是合理的。")

    log()

    # 期望 run length 对比
    log("连续段长度与 IID 对比:")
    log(f"  IID Bernoulli(p_even={avg_p_even:.4f}):")
    expected_even_run = 1 / (1 - avg_p_even) if avg_p_even < 1 else float('inf')
    expected_odd_run = 1 / (1 - avg_p_odd) if avg_p_odd < 1 else float('inf')
    log(f"    期望连续偶数段长度: 1/(1-p_even) = {expected_even_run:.4f}")
    log(f"    期望连续奇数段长度: 1/(1-p_odd) = {expected_odd_run:.4f}")
    log(f"  实际观测:")
    log(f"    平均连续偶数段长度: {avg_even_run:.4f}")
    log(f"    平均连续奇数段长度: {avg_odd_run:.4f}")

    even_run_ratio = avg_even_run / expected_even_run if expected_even_run > 0 else 0
    odd_run_ratio = avg_odd_run / expected_odd_run if expected_odd_run > 0 else 0
    log(f"  偶数段比值 (实际/IID期望): {even_run_ratio:.4f}")
    log(f"  奇数段比值 (实际/IID期望): {odd_run_ratio:.4f}")
    if even_run_ratio > 1.05 or odd_run_ratio > 1.05:
        log("  -> 连续段长度超出 IID 预期，支持正自相关假说")
    elif even_run_ratio < 0.95 or odd_run_ratio < 0.95:
        log("  -> 连续段长度低于 IID 预期，支持负自相关（交替倾向）假说")
    else:
        log("  -> 连续段长度接近 IID 预期，与 IID 模型一致")

    log()

    # Markov vs IID: 用 chi-squared 检验转移概率是否等于边际概率
    log("Markov 链 vs IID 的 Chi-squared 检验:")
    from scipy.stats import chi2
    for r in results:
        # 重新计算转移计数
        par = all_parities[results.index(r)]
        counts_tm, probs_tm = transition_matrix(par)
        n_trans = counts_tm.sum()
        pe = r['p_even']
        po = r['p_odd']
        # 期望计数 (IID): E[i->j] = n_from_i * p_j
        chi2_stat = 0
        for i in range(2):
            row_sum = counts_tm[i].sum()
            if row_sum == 0:
                continue
            expected = np.array([row_sum * pe, row_sum * po])
            chi2_stat += np.sum((counts_tm[i] - expected) ** 2 / expected)

        # df = (2-1)*(2-1) = 1
        p_chi = 1 - chi2.cdf(chi2_stat, df=1)
        sig = "***" if p_chi < 0.05 else ""
        log(f"  n={r['n']:>10}: chi2={chi2_stat:>8.4f}, p={p_chi:.6f} {sig}")

    log()

    # 总结
    log("=" * 78)
    log("总结")
    log("=" * 78)
    log()
    log(f"1. 后峰序列平均偶数步占比: {avg_p_even:.4f} (~{avg_p_even*100:.1f}%)")
    log(f"   与已知结果 ~51% 的关系: {'一致' if abs(avg_p_even - 0.51) < 0.05 else '有偏差'}")
    log()
    log(f"2. 平均 lag-1 ACF: {mean_lag1:.6f}")
    sig_str = "显著非零" if p_val < 0.05 else "不显著"
    log(f"   统计显著性: {sig_str} (p = {p_val:.4f})")
    log()

    n_sig_lags = 0
    for k in range(max_lag):
        vals = [r['acf'][k] for r in results]
        _, p = ttest_1samp(vals, 0)
        if p < 0.05:
            n_sig_lags += 1
    log(f"3. 20 个 lag 中有 {n_sig_lags} 个在跨案例 t 检验中显著")
    log(f"   (IID 零假设下期望 ~1 个)")
    log()

    if mean_lag1 > 0 and p_val < 0.05:
        log("4. 结论: 后峰奇偶序列存在正的短程自相关。")
        log("   偶数步和奇数步各自倾向于连续出现（聚集效应）。")
        log("   这为 staircase pattern 提供了统计基础。")
        log("   对 lambda 的精确值：自相关不影响期望衰减速率，")
        log("   但增大了衰减路径的方差，使极端偏差更可能出现。")
    elif mean_lag1 < 0 and p_val < 0.05:
        log("4. 结论: 后峰奇偶序列存在负的短程自相关（交替倾向）。")
        log("   奇偶步倾向于交替出现，衰减路径比 IID 模型更规律。")
        log("   lambda ~ 0.153 的期望值不受影响，但路径方差被 IID 模型高估。")
    elif abs(mean_lag1) > 0 and p_val < 0.10:
        log(f"4. 结论: lag-1 自相关有边际显著趋势 (p={p_val:.4f})。")
        log("   需要更多案例来确认。")
    else:
        log("4. 结论: 后峰奇偶序列的自相关性不显著。")
        log("   IID Bernoulli 模型是合理的近似。")
        log("   lambda ~ 0.153 的推导中 IID 假设成立。")

    log()
    log("=" * 78)

    # 保存结果
    outpath = "/Users/otis/Desktop/数学研究项目/juggler/results/autocorrelation_analysis.txt"
    with open(outpath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(output_lines))
    print(f"\n结果已保存到: {outpath}")


if __name__ == "__main__":
    main()
