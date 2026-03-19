"""
Juggler 序列正式验证 - GMP 加速版
目标：10^9 (当前记录 10^6 的 1000 倍)
"""
import time
import sys
import os
import json
from multiprocessing import Pool, cpu_count

sys.path.insert(0, '/Users/otis/Desktop/数学研究项目/.venv/lib/python3.14/site-packages')
import gmpy2
from gmpy2 import mpz, isqrt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def juggler_verify_gmp(n):
    """GMP 加速的 Juggler 序列验证"""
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
        bits = int(current.bit_length())
        if bits > max_bits:
            max_bits = bits
            max_step = steps

    dec_digits = (max_bits * 30103 + 99999) // 100000
    reached = (current == 1)
    return (n, reached, steps, dec_digits, max_step)


def worker_batch(args):
    """工作进程：验证一个范围"""
    batch_start, batch_end, worker_id = args

    verified = 0
    max_digits = 0
    max_digits_n = 0
    max_steps = 0
    max_steps_n = 0
    extreme = []  # 中间值 > 100万位
    failures = []

    report_interval = 5_000_000  # 每 500 万个报一次进度
    batch_t0 = time.perf_counter()

    for n in range(batch_start, batch_end):
        if n <= 1:
            continue

        r = juggler_verify_gmp(n)
        n_val, reached, steps, dec_digits, peak_step = r
        verified += 1

        if dec_digits > max_digits:
            max_digits = dec_digits
            max_digits_n = n
        if steps > max_steps:
            max_steps = steps
            max_steps_n = n

        if dec_digits > 1_000_000:
            extreme.append({
                "n": n, "steps": steps, "max_digits": dec_digits,
                "peak_step": peak_step, "reached_1": reached,
            })
        if not reached:
            failures.append({"n": n, "steps": steps, "max_digits": dec_digits})

        if verified % report_interval == 0:
            elapsed = time.perf_counter() - batch_t0
            rate = verified / elapsed
            print(f"  [Worker {worker_id:>2}] {verified:>10,} / {batch_end-batch_start:,} "
                  f"({verified*100/(batch_end-batch_start):.0f}%) "
                  f"速率={rate:,.0f}/s 最大={max_digits:,}位",
                  flush=True)

    total_time = time.perf_counter() - batch_t0
    return {
        "worker_id": worker_id,
        "verified": verified,
        "max_digits": max_digits, "max_digits_n": max_digits_n,
        "max_steps": max_steps, "max_steps_n": max_steps_n,
        "extreme": extreme, "failures": failures,
        "time": round(total_time, 2),
    }


def run_verification(limit, num_workers=None):
    if num_workers is None:
        num_workers = cpu_count()

    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"{'='*70}")
    print(f"Juggler 序列正式验证 (GMP 加速)")
    print(f"{'='*70}")
    print(f"日期: {timestamp}")
    print(f"验证范围: 2 ~ {limit:,}")
    print(f"CPU: {num_workers} 核")
    print(f"加速: gmpy2 {gmpy2.version}")
    print(f"{'='*70}")
    sys.stdout.flush()

    batch_size = (limit - 2) // num_workers
    batches = []
    for i in range(num_workers):
        b_start = 2 + i * batch_size
        b_end = 2 + (i + 1) * batch_size
        if i == num_workers - 1:
            b_end = limit + 1
        batches.append((b_start, b_end, i))

    t0 = time.perf_counter()
    with Pool(num_workers) as pool:
        results = pool.map(worker_batch, batches)
    total_time = time.perf_counter() - t0

    # 合并
    total_verified = sum(r["verified"] for r in results)
    all_extreme = []
    all_failures = []
    g_max_digits = 0; g_max_digits_n = 0
    g_max_steps = 0; g_max_steps_n = 0

    for r in results:
        all_extreme.extend(r["extreme"])
        all_failures.extend(r["failures"])
        if r["max_digits"] > g_max_digits:
            g_max_digits = r["max_digits"]; g_max_digits_n = r["max_digits_n"]
        if r["max_steps"] > g_max_steps:
            g_max_steps = r["max_steps"]; g_max_steps_n = r["max_steps_n"]

    rate = total_verified / total_time
    all_extreme.sort(key=lambda x: -x["max_digits"])

    if total_time >= 3600:
        time_str = f"{total_time/3600:.1f} 小时"
    elif total_time >= 60:
        time_str = f"{total_time/60:.1f} 分钟"
    else:
        time_str = f"{total_time:.1f} 秒"

    print(f"\n{'='*70}")
    print(f"验证结果")
    print(f"{'='*70}")

    if not all_failures:
        print(f"\n✅ 猜想验证通过！")
        print(f"   所有 {total_verified:,} 个起始值的 Juggler 序列均到达 1")
    else:
        print(f"\n⚠️  {len(all_failures)} 个异常（需补验）:")
        for f in all_failures[:20]:
            print(f"   n={f['n']}: {f['steps']}步, {f['max_digits']:,}位")

    print(f"\n统计:")
    print(f"  验证数: {total_verified:,}")
    print(f"  耗时: {time_str}")
    print(f"  速率: {rate:,.0f}/s ({num_workers}核)")
    print(f"  最大中间值: n={g_max_digits_n:,} → {g_max_digits:,} 位")
    print(f"  最多步数: n={g_max_steps_n:,} → {g_max_steps} 步")
    print(f"  中间值>100万位: {len(all_extreme)} 个")

    print(f"\n极端案例 Top 20:")
    for e in all_extreme[:20]:
        print(f"  n={e['n']:>13,}  {e['steps']:>5}步  {e['max_digits']:>15,}位  峰值第{e['peak_step']:>4}步")

    # 保存
    report = {
        "verification": {
            "conjecture": "Juggler sequence reaches 1 for all positive integers",
            "range": [2, limit],
            "total_verified": total_verified,
            "result": "PASS" if not all_failures else f"{len(all_failures)} NEED REVERIFICATION",
            "failures_count": len(all_failures),
            "failures": all_failures[:100],
        },
        "records": {
            "max_intermediate_digits": g_max_digits,
            "max_intermediate_n": g_max_digits_n,
            "max_steps": g_max_steps,
            "max_steps_n": g_max_steps_n,
        },
        "extreme_cases_over_1M_digits": all_extreme,
        "computation": {
            "date": timestamp,
            "elapsed_seconds": round(total_time, 2),
            "rate_per_second": round(rate, 0),
            "num_workers": num_workers,
            "accelerator": f"gmpy2 (GMP {gmpy2.gmp_version()})",
            "python_version": sys.version.split()[0],
        },
    }
    out_path = os.path.join(RESULTS_DIR, f"verification_{limit}_gmp.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000_000
    run_verification(limit)
