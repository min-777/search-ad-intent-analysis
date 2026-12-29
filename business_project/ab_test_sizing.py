"""A/B 实验样本量估算（两个比例比较的近似公式）。"""
from pathlib import Path
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "business_project"
OUTPUT.mkdir(parents=True, exist_ok=True)

def sample_size_per_arm(p, relative_mde, alpha=0.05, power=0.8):
    """近似计算每组所需用户/样本数。"""
    delta = p * relative_mde
    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)
    n = 2 * (z_alpha + z_power) ** 2 * p * (1 - p) / (delta ** 2)
    return int(np.ceil(n)), delta

import numpy as np

baseline = 0.04824  # 24 日 Top 10% 实际成交率，作为高意向组参考
rows = []
for relative_mde in [0.05, 0.10, 0.20]:
    n, delta = sample_size_per_arm(baseline, relative_mde)
    rows.append({
        "baseline_rate": baseline,
        "relative_mde": relative_mde,
        "absolute_mde": delta,
        "sample_per_arm": n,
        "total_two_arms": n * 2,
        "alpha": 0.05,
        "power": 0.8,
    })

df = pd.DataFrame(rows)
df.to_csv(OUTPUT / "ab_test_sample_size.csv", index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
