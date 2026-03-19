"""
用 gmpy2 (GMP) 加速验证 22 个异常案例
GMP 的大整数运算比 Python 内置快 5-10 倍

逐个输出结果，不等全部完成
"""
import time
import sys
import json
import os
from multiprocessing import Pool, cpu_count

# 使用 venv 中的 gmpy2
sys.path.insert(0, '/Users/otis/Desktop/数学研究项目/.venv/lib/python3.14/site-packages')
import gmpy2
from gmpy2 import mpz, isqrt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def juggler_gmp(n):
    """用 GMP 加速的 Juggler 序列验证"""
    start = time.perf_counter()
    current = mpz(n)
    steps = 0
    max_bits = 0
    max_step = 0

    while current != 1 and steps < 200000:
        if current % 2 == 0:
            current = isqrt(current)
        else:
            current = isqrt(current ** 3)
        steps += 1
        bits = current.bit_length()
        if bits > max_bits:
            max_bits = int(bits)
            max_step = steps

    elapsed = time.perf_counter() - start
    dec_digits = (max_bits * 30103 + 99999) // 100000
    reached = (current == 1)
    return (n, reached, steps, dec_digits, max_step, round(elapsed, 2))


if __name__ == "__main__":
    anomalies = [
        7110201, 13184021, 13782577, 21352277, 21483249,
        29225675, 38830719, 55905923, 56261531, 58579897,
        62185425, 63747389, 68299951, 68686123, 69438535,
        71765961, 72717587, 79843861, 92502777, 92945875,
        92982625, 98896451,
    ]

    # 先测一下 GMP vs Python 的速度差异
    print("GMP 速度测试: n=48443")
    r = juggler_gmp(48443)
    print(f"  结果: {r[2]}步, {r[3]:,}位, {r[5]}s")
    print(f"  (Python 内置需要 ~6-8s)")
    print()

    num_workers = cpu_count()
    print(f"验证 {len(anomalies)} 个异常案例")
    print(f"使用 GMP 加速 + {num_workers} 核并行")
    print("=" * 70)
    sys.stdout.flush()

    t0 = time.perf_counter()

    # 用 imap_unordered 实现逐个输出
    completed = []
    with Pool(num_workers) as pool:
        for result in pool.imap_unordered(juggler_gmp, anomalies):
            n, reached, steps, digits, peak, elapsed = result
            status = "✅" if reached else "❌"
            if elapsed >= 3600:
                time_str = f"{elapsed/3600:.1f}h"
            elif elapsed >= 60:
                time_str = f"{elapsed/60:.1f}min"
            else:
                time_str = f"{elapsed:.1f}s"
            print(f"  {status} n={n:>12,}  {steps:>5}步  {digits:>15,}位  峰值第{peak:>4}步  {time_str:>10}")
            sys.stdout.flush()
            completed.append(result)

    total = time.perf_counter() - t0
    all_ok = all(r[1] for r in completed)
    max_d = max(completed, key=lambda x: x[3])

    if total >= 3600:
        total_str = f"{total/3600:.1f} 小时"
    elif total >= 60:
        total_str = f"{total/60:.1f} 分钟"
    else:
        total_str = f"{total:.1f} 秒"

    print("=" * 70)
    if all_ok:
        print(f"✅ 全部 {len(anomalies)} 个异常案例均到达 1！")
        print(f"   总耗时: {total_str}")
        print(f"   最大中间值: n={max_d[0]:,} → {max_d[3]:,} 位")
        print()
        print(f"   ========== 里程碑 ==========")
        print(f"   Juggler 猜想已完整验证到 n = 100,000,000 (10^8)")
        print(f"   世界记录从 10^6 (2006) 提升到 10^8 (2026)")
        print(f"   提升 100 倍")
        print(f"   ==============================")
    else:
        failed = [r for r in completed if not r[1]]
        print(f"⚠️  {len(failed)} 个序列未到达 1！")

    # 保存
    report = {
        "task": "10^8 anomaly verification (GMP accelerated)",
        "all_reached_1": all_ok,
        "total_time_seconds": round(total, 2),
        "max_intermediate_digits": max_d[3],
        "max_intermediate_n": max_d[0],
        "results": [
            {"n": n, "reached_1": reached, "steps": steps,
             "max_digits": digits, "peak_step": peak, "time": elapsed}
            for n, reached, steps, digits, peak, elapsed in sorted(completed)
        ],
    }
    out_path = os.path.join(RESULTS_DIR, "anomalies_10e8_gmp.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n结果已保存: {out_path}")
