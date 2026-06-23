"""
Entry point of the experiment
Main orchestration script that executes the complete training, evaluation, and plotting lifecycle
"""

import json
import numpy as np

from constants import SEEDS, TOTAL_TIMESTEPS, STAGE_DURATIONS, DAMPING_STAGES, FLAT_DAMPING_RANGE, TEST_CONFIGS
from pipeline import STRATEGY_FACTORIES, train, evaluate, compute_summary, run_significance_tests
from outputs import print_summary, print_robustness, print_significance
from visualisations import plot_all

def main():
    results = {v: {str(s): {} for s in SEEDS} for v in STRATEGY_FACTORIES}

    for variant_name, make_env_fn in STRATEGY_FACTORIES.items():
        print(f"\n{'=' * 65}")
        print(f"  STRATEGY: {variant_name}")
        print(f"{'=' * 65}")
        for seed in SEEDS:
            model = train(variant_name, make_env_fn, seed)
            for cfg in TEST_CONFIGS:
                ep_rewards = evaluate(model, cfg["damping_scale"], seed)
                results[variant_name][str(seed)][cfg["name"]] = ep_rewards
                print(
                    f"    {cfg['name']:<16}"
                    f"  mean = {np.mean(ep_rewards):8.1f}"
                    f"  std = {np.std(ep_rewards):.1f}"
                )

    summary = compute_summary(results)
    sig_results = run_significance_tests(results, summary)

    print_summary(summary)
    print_robustness(summary)
    print_significance(sig_results)
    plot_all(summary)

    out = {
        "config": {
            "seeds": SEEDS,
            "total_timesteps": TOTAL_TIMESTEPS,
            "stage_durations": STAGE_DURATIONS,
            "damping_stages": DAMPING_STAGES,
            "flat_range": FLAT_DAMPING_RANGE,
            "test_configs": TEST_CONFIGS,
        },
        "raw_results": results,
        "summary": summary,
        "significance": sig_results,
    }
    with open("experiment_results.json", "w") as f:
        json.dump(out, f, indent = 2, default = float)
    print("\nResults saved to experiment_results.json")

if __name__ == "__main__":
    main()