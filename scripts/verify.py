"""
Juggler 序列正式验证程序
目标：将世界计算记录从 10^6 推进到 10^8+

Juggler 序列定义：
  a(0) = n
  a(k+1) = floor(a(k)^(1/2))   如果 a(k) 是偶数
  a(k+1) = floor(a(k)^(3/2))   如果 a(k) 是奇数

猜想：对所有正整数 n，序列最终到达 1。

当前世界记录：已验证到 n = 10^6 (E. W. Weisstein, 2006)
"""
import math
import time
import sys
import os
import json
from multiprocessing import Pool, cpu_count
from datetime import datetime

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def juggler_verify_single(n):
    """
    验证单个起始值的 Juggler 序列。
    返回 (n, reached_1, steps, max_digits, max_step, time_seconds)
    """
    start = time.perf_counter()
    current = n
    steps = 0
    max_digits = 0
    max_step = 0

    # 安全阈值：中间值超过 200万位 或步数超过 50000 → 标记异常
    MAX_STEPS = 100000
    MAX_BITS = 35_000_000  # 约 1000 万位十进制

    while current != 1 and steps < MAX_STEPS:
        if current % 2 == 0:
            current = math.isqrt(current)
        else:
            current = math.isqrt(current ** 3)

        steps += 1
        bits = current.bit_length()
        if bits > max_digits:
            max_digits = bits
            max_step = steps
            if bits > MAX_BITS:
                elapsed = time.perf_counter() - start
                # 转换 bit_length 到十进制位数的估计
                dec_digits = (max_digits * 30103 + 99999) // 100000
                return (n, False, steps, dec_digits, max_step, elapsed)

    elapsed = time.perf_counter() - start
    dec_digits = (max_digits * 30103 + 99999) // 100000
    return (n, current == 1, steps, dec_digits, max_step, elapsed)


def worker_verify_range(args):
    """工作进程：验证 [range_start, range_end) 范围"""
    range_start, range_end, worker_id = args

    verified = 0
    max_time = 0
    max_time_n = 0
    max_digits = 0
    max_digits_n = 0
    max_steps = 0
    max_steps_n = 0
    extreme_cases = []  # 耗时 > 0.5s 或位数 > 10000
    anomalies = []      # 未到达 1

    for n in range(range_start, range_end):
        if n <= 1:
            continue

        r = juggler_verify_single(n)
        n_val, reached, steps, dec_digits, peak_step, elapsed = r
        verified += 1

        if elapsed > max_time:
            max_time = elapsed
            max_time_n = n
        if dec_digits > max_digits:
            max_digits = dec_digits
            max_digits_n = n
        if steps > max_steps:
            max_steps = steps
            max_steps_n = n

        if elapsed > 0.5 or dec_digits > 10000:
            extreme_cases.append({
                "n": n, "steps": steps, "max_digits": dec_digits,
                "peak_step": peak_step, "time": round(elapsed, 4),
                "reached_1": reached,
            })

        if not reached:
            anomalies.append({
                "n": n, "steps": steps, "max_digits": dec_digits,
                "peak_step": peak_step, "time": round(elapsed, 4),
            })

    return {
        "worker_id": worker_id,
        "range": [range_start, range_end],
        "verified": verified,
        "max_time": max_time, "max_time_n": max_time_n,
        "max_digits": max_digits, "max_digits_n": max_digits_n,
        "max_steps": max_steps, "max_steps_n": max_steps_n,
        "extreme_cases": extreme_cases,
        "anomalies": anomalies,
    }


def run_verification(limit, num_workers=None):
    """正式验证主程序"""
    if num_workers is None:
        num_workers = cpu_count()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"{'='*70}")
    print(f"Juggler 序列正式验证")
    print(f"{'='*70}")
    print(f"日期: {timestamp}")
    print(f"验证范围: 2 ~ {limit:,}")
    print(f"CPU 核心: {num_workers}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"平台: {sys.platform}")
    print(f"当前世界记录: 10^6 (Weisstein, 2006)")
    print(f"{'='*70}\n")

    # 分配任务
    batch_size = max(1, (limit - 2) // num_workers)
    batches = []
    for i in range(num_workers):
        b_start = 2 + i * batch_size
        b_end = 2 + (i + 1) * batch_size
        if i == num_workers - 1:
            b_end = limit + 1
        batches.append((b_start, b_end, i))

    print(f"启动 {num_workers} 个工作进程...")
    t_start = time.perf_counter()

    with Pool(num_workers) as pool:
        results = pool.map(worker_verify_range, batches)

    t_elapsed = time.perf_counter() - t_start

    # 合并结果
    total_verified = sum(r["verified"] for r in results)
    all_extreme = []
    all_anomalies = []

    g_max_time = 0; g_max_time_n = 0
    g_max_digits = 0; g_max_digits_n = 0
    g_max_steps = 0; g_max_steps_n = 0

    for r in results:
        all_extreme.extend(r["extreme_cases"])
        all_anomalies.extend(r["anomalies"])
        if r["max_time"] > g_max_time:
            g_max_time = r["max_time"]; g_max_time_n = r["max_time_n"]
        if r["max_digits"] > g_max_digits:
            g_max_digits = r["max_digits"]; g_max_digits_n = r["max_digits_n"]
        if r["max_steps"] > g_max_steps:
            g_max_steps = r["max_steps"]; g_max_steps_n = r["max_steps_n"]

    rate = total_verified / t_elapsed

    # 输出结果
    print(f"\n{'='*70}")
    print(f"验证结果")
    print(f"{'='*70}")

    if not all_anomalies:
        print(f"\n✅ 猜想验证通过！")
        print(f"   所有 {total_verified:,} 个起始值 (2 ~ {limit:,}) 的")
        print(f"   Juggler 序列均到达 1。")
    else:
        print(f"\n⚠️  发现 {len(all_anomalies)} 个异常案例（未在阈值内到达 1）：")
        for a in all_anomalies:
            print(f"   n={a['n']}: {a['steps']}步, 最大{a['max_digits']:,}位, "
                  f"耗时{a['time']}s")

    print(f"\n统计:")
    print(f"  验证数量: {total_verified:,}")
    print(f"  总耗时: {t_elapsed:.2f} 秒")
    print(f"  速率: {rate:,.0f} 个/秒 ({num_workers} 核)")
    print(f"  最慢: n={g_max_time_n:,} ({g_max_time:.3f}s)")
    print(f"  最大中间值: n={g_max_digits_n:,} (达 {g_max_digits:,} 位)")
    print(f"  最多步数: n={g_max_steps_n:,} ({g_max_steps} 步)")

    if all_extreme:
        all_extreme.sort(key=lambda x: -x["max_digits"])
        print(f"\n极端案例 (耗时>0.5s 或 中间值>10000位):")
        print(f"  {'n':>12} {'步数':>6} {'最大位数':>12} {'峰值步':>6} {'耗时':>8}")
        for e in all_extreme[:30]:
            print(f"  {e['n']:>12,} {e['steps']:>6} {e['max_digits']:>12,} "
                  f"{e['peak_step']:>6} {e['time']:>8.3f}s")

    # 保存完整结果
    report = {
        "verification": {
            "conjecture": "Juggler sequence reaches 1 for all positive integers",
            "range_verified": [2, limit],
            "total_verified": total_verified,
            "result": "PASS" if not all_anomalies else "ANOMALIES_FOUND",
            "anomalies": all_anomalies,
        },
        "records": {
            "max_intermediate_digits": g_max_digits,
            "max_intermediate_n": g_max_digits_n,
            "max_steps": g_max_steps,
            "max_steps_n": g_max_steps_n,
            "slowest_time": round(g_max_time, 4),
            "slowest_n": g_max_time_n,
        },
        "extreme_cases": all_extreme,
        "computation": {
            "date": timestamp,
            "elapsed_seconds": round(t_elapsed, 2),
            "rate_per_second": round(rate, 0),
            "num_workers": num_workers,
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
            "previous_world_record": "10^6 (Weisstein, 2006)",
        },
    }

    out_path = os.path.join(RESULTS_DIR, f"verification_{limit}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n完整结果已保存: {out_path}")

    return report


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000_000
    run_verification(limit)
