"""Handles console printouts and formatting for metrics, robustness drops, and statistical significance"""

from constants import TEST_CONFIGS
from pipeline import robustness_drop

def print_summary(summary):
    print("\nRobustness metrics (mean ± std across seeds × episodes):")
    print(f"{'Strategy':<28} {'Config':<16} {'Mean':>8} {'Std':>8}")
    print("-" * 64)
    for variant in summary:
        for cfg in TEST_CONFIGS:
            name = cfg["name"]
            m = summary[variant][name]
            print(f"{variant:<28} {name:<16} {m['mean']:>8.1f} {m['std']:>8.1f}")
        print()

def print_robustness(summary):
    print("Robustness drop (mean reward fall below own default):")
    for variant in summary:
        drop = robustness_drop(summary, variant)
        print(f"  {variant:<28}  drop = {drop:.1f}")

def print_significance(test_results):
    print("\nSignificance tests (Mann-Whitney U, pooled across seeds):")
    for pair, configs in test_results.items():
        print(f"\n  {pair}")
        for cfg_name, r in configs.items():
            sig = "significant" if r["significant"] else "n.s."
            print(
                f"    {cfg_name:<16}  p = {r['p_value']:.4f}  ({sig})"
                f"  means: {r['mean_a']:.1f} vs {r['mean_b']:.1f}"
            )