"""Generates and saves diagnostic plots including bar charts, reward profiles, and generalization gaps"""

import matplotlib.pyplot as plt
import numpy as np

from constants import TEST_CONFIGS, COLORS, LABELS
from pipeline import STRATEGY_FACTORIES, robustness_drop

def _bar_group(ax, config_names, data, ylabel, title):
    x = np.arange(len(config_names))
    width = 0.25
    offset = [-width, 0, width]
    variants = list(STRATEGY_FACTORIES.keys())

    for i, variant in enumerate(variants):
        means = [data[variant][cfg]["mean"] for cfg in config_names]
        stds = [data[variant][cfg]["std"] for cfg in config_names]
        ax.bar(
            x + offset[i], means, width,
            yerr = stds, capsize = 4,
            label = LABELS[variant],
            color = COLORS[variant],
            alpha = 0.88,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(config_names, rotation = 20, ha = "right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize = 8)
    ax.grid(axis = "y", alpha = 0.3)
    ax.axhline(0, color = "black", linewidth = 0.6)

def plot_robustness_bars(summary, out_path = "fig_robustness_bars.png"):
    fig, ax = plt.subplots(figsize = (10, 5))
    config_names = [cfg["name"] for cfg in TEST_CONFIGS]
    _bar_group(ax, config_names, summary, "Average Reward", "Reward by Damping Condition")
    plt.tight_layout()
    plt.savefig(out_path, dpi = 150)
    plt.close()
    print(f"Saved: {out_path}")

def plot_damping_profile(summary, out_path = "fig_damping_profile.png"):
    ordered = sorted(TEST_CONFIGS, key = lambda c: c["damping_scale"])
    x_labels = [f"d×{c['damping_scale']}" for c in ordered]
    x = np.arange(len(ordered))

    fig, ax = plt.subplots(figsize = (9, 5))
    for variant in STRATEGY_FACTORIES:
        means = [summary[variant][c["name"]]["mean"] for c in ordered]
        stds = [summary[variant][c["name"]]["std"] for c in ordered]
        ax.plot(x, means, marker = "o", label = LABELS[variant],
                color = COLORS[variant], linewidth = 2)
        ax.fill_between(x,
                        np.array(means) - np.array(stds),
                        np.array(means) + np.array(stds),
                        alpha = 0.15, color = COLORS[variant])

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Average Reward")
    ax.set_title("Reward Profile Across Damping Scales")
    ax.legend()
    ax.grid(alpha = 0.3)
    ax.axhline(0, color = "black", linewidth = 0.6)
    plt.tight_layout()
    plt.savefig(out_path, dpi = 150)
    plt.close()
    print(f"Saved: {out_path}")

def plot_generalization_gap(summary, out_path = "fig_generalization_gap.png"):
    perturbed = [cfg["name"] for cfg in TEST_CONFIGS if cfg["name"] != "default"]
    x = np.arange(len(perturbed))
    width = 0.25
    offset = [-width, 0, width]
    variants = list(STRATEGY_FACTORIES.keys())

    fig, ax = plt.subplots(figsize = (9, 5))
    for i, variant in enumerate(variants):
        default_mean = summary[variant]["default"]["mean"]
        gaps = [default_mean - summary[variant][cfg]["mean"] for cfg in perturbed]
        ax.bar(
            x + offset[i], gaps, width,
            label = LABELS[variant],
            color = COLORS[variant],
            alpha = 0.88,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(perturbed, rotation = 20, ha = "right")
    ax.set_ylabel("Reward Drop (default − perturbed)")
    ax.set_title("Generalization Gap per Condition\n(lower = more robust)")
    ax.axhline(0, color = "black", linewidth = 0.8)
    ax.legend(fontsize = 8)
    ax.grid(axis = "y", alpha = 0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi = 150)
    plt.close()
    print(f"Saved: {out_path}")

def plot_robustness_metric(summary, out_path = "fig_robustness_metric.png"):
    variants = list(STRATEGY_FACTORIES.keys())
    drops = [robustness_drop(summary, v) for v in variants]
    colors = [COLORS[v] for v in variants]
    labels = [LABELS[v] for v in variants]

    fig, ax = plt.subplots(figsize = (7, 5))
    bars = ax.bar(labels, drops, color = colors, alpha = 0.88, width = 0.5)
    ax.bar_label(bars, fmt = "%.1f", padding = 4, fontsize = 10)
    ax.set_ylabel("Mean Reward Drop Below Default")
    ax.set_title("Robustness Metric Comparison\n(lower = more robust)")
    ax.grid(axis = "y", alpha = 0.3)
    ax.set_ylim(0, max(drops) * 1.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi = 150)
    plt.close()
    print(f"Saved: {out_path}")

def plot_all(summary):
    plot_robustness_bars(summary)
    plot_damping_profile(summary)
    plot_generalization_gap(summary)
    plot_robustness_metric(summary)