"""Provides functions for environment initialization, RL agent training, evaluation, and statistical analysis"""

import gymnasium as gym
import numpy as np
from scipy.stats import mannwhitneyu
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from constants import PPO_VERBOSE, TOTAL_TIMESTEPS, TEST_EPISODES, TEST_CONFIGS, SEEDS
from wrappers import FixedDampingWrapper, CurriculumDampingWrapper, FlatDampingWrapper

def _make_env(wrapper_cls, seed, **wrapper_kwargs):
    def _init():
        env = gym.make("HalfCheetah-v5")
        env = wrapper_cls(env, **wrapper_kwargs)
        env.reset(seed = seed)
        return env
    return _init

def make_baseline_env(seed):
    return _make_env(FixedDampingWrapper, seed)

def make_curriculum_env(seed):
    rng = np.random.default_rng(seed)
    return _make_env(CurriculumDampingWrapper, seed, rng = rng)

def make_flat_env(seed):
    rng = np.random.default_rng(seed)
    return _make_env(FlatDampingWrapper, seed, rng = rng)

# this dictionary constant lives here to avoid circular imports between pipeline.py and wrappers.py
STRATEGY_FACTORIES = {
    "baseline": make_baseline_env,
    "curriculum_damping": make_curriculum_env,
    "flat_damping": make_flat_env,
}

def train(variant_name, make_env_fn, seed):
    print(f"  Training {variant_name} | seed = {seed}")
    env = DummyVecEnv([make_env_fn(seed)])
    model = PPO(
        "MlpPolicy", env,
        learning_rate = 3e-4,
        n_steps = 2048,
        batch_size = 64,
        n_epochs = 10,
        clip_range = 0.2,
        gamma = 0.99,
        gae_lambda = 0.95,
        ent_coef = 0.0,
        vf_coef = 0.5,
        verbose = PPO_VERBOSE,
        seed = seed,
    )
    model.learn(total_timesteps = TOTAL_TIMESTEPS)
    env.close()
    return model

def evaluate(model, damping_scale, seed, n_episodes = TEST_EPISODES):
    env = DummyVecEnv([
        _make_env(FixedDampingWrapper, seed, damping_scale = damping_scale)
    ])
    rewards, ep_reward = [], 0.0
    obs = env.reset()
    while len(rewards) < n_episodes:
        action, _ = model.predict(obs, deterministic = True)
        obs, reward, done, _ = env.step(action)
        ep_reward += reward[0]
        if done[0]:
            rewards.append(ep_reward)
            ep_reward = 0.0
            obs = env.reset()
    env.close()
    return rewards

def compute_summary(results):
    summary = {}
    for variant in results:
        summary[variant] = {}
        for cfg in TEST_CONFIGS:
            name = cfg["name"]
            all_rewards = []
            for seed in SEEDS:
                all_rewards.extend(results[variant][str(seed)][name])
            summary[variant][name] = {
                "mean": float(np.mean(all_rewards)),
                "std": float(np.std(all_rewards)),
            }
    return summary

def robustness_drop(summary, variant):
    default_mean = summary[variant]["default"]["mean"]
    drops = [
        default_mean - summary[variant][cfg["name"]]["mean"]
        for cfg in TEST_CONFIGS
        if cfg["name"] != "default"
        and summary[variant][cfg["name"]]["mean"] < default_mean
    ]
    return float(np.mean(drops)) if drops else 0.0

def run_significance_tests(results, summary):
    pooled = {v: {} for v in results}
    for variant in results:
        for cfg in TEST_CONFIGS:
            name = cfg["name"]
            pooled[variant][name] = []
            for seed in SEEDS:
                pooled[variant][name].extend(results[variant][str(seed)][name])

    pairs = [
        ("baseline", "curriculum_damping"),
        ("baseline", "flat_damping"),
        ("curriculum_damping", "flat_damping"),
    ]
    test_results = {}
    for a, b in pairs:
        test_results[f"{a}_vs_{b}"] = {}
        for cfg in TEST_CONFIGS:
            name = cfg["name"]
            stat, p = mannwhitneyu(pooled[a][name], pooled[b][name], alternative = "two-sided")
            test_results[f"{a}_vs_{b}"][name] = {
                "p_value": float(p),
                "significant": p < 0.05,
                "mean_a": summary[a][name]["mean"],
                "mean_b": summary[b][name]["mean"],
            }
    return test_results