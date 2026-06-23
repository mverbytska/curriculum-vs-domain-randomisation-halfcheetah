"""Contains constants, hyperparameters, experimental configurations, and visual themes"""

SEEDS = [42, 123, 777]
TOTAL_TIMESTEPS = 1_000_000
TEST_EPISODES = 20
PPO_VERBOSE = 0

STAGE_DURATIONS = [100_000, 200_000, 300_000, 400_000]
assert sum(STAGE_DURATIONS) == TOTAL_TIMESTEPS

DEFAULT_FRICTION = 0.4
DEFAULT_DAMPING_SCALE = 1.0

DAMPING_STAGES = [
    (0.90, 1.10),
    (0.70, 1.30),
    (0.50, 1.50),
    (0.20, 2.00),
]

FLAT_DAMPING_RANGE = (0.20, 2.00)

TEST_CONFIGS = [
    {"name": "default", "damping_scale": 1.0},
    {"name": "low_damping", "damping_scale": 0.3},
    {"name": "high_damping", "damping_scale": 2.0},
    {"name": "very_low_d", "damping_scale": 0.15},
    {"name": "very_high_d", "damping_scale": 2.5},
]

COLORS = {
    "baseline": "#AA4499",
    "curriculum_damping": "#44AA99",
    "flat_damping": "#DDAA33",
}

LABELS = {
    "baseline": "Baseline PPO",
    "curriculum_damping": "Curriculum Damping PPO",
    "flat_damping": "Flat Randomization PPO",
}
