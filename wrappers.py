"""Defines Gym environment wrappers for the baseline (fixed), random domain (flat), and curriculum-based damping modifications"""

import gymnasium as gym
import numpy as np
from constants import (DEFAULT_FRICTION, DEFAULT_DAMPING_SCALE, 
                       DAMPING_STAGES, STAGE_DURATIONS, FLAT_DAMPING_RANGE)

class DampingWrapper(gym.Wrapper):
    """
    Base wrapper that controls dof_damping via a scalar multiplier.
    Friction is always fixed at DEFAULT_FRICTION.
    Subclasses override _sample_scale() to implement different strategies.
    """

    def __init__(self, env):
        super().__init__(env)
        self._base_damping = None

    def _sample_scale(self):
        return DEFAULT_DAMPING_SCALE

    def _apply(self, scale):
        m = self.unwrapped.model
        if self._base_damping is None:
            self._base_damping = m.dof_damping.copy()
        m.geom_friction[:, 0] = DEFAULT_FRICTION
        m.dof_damping[:] = self._base_damping * scale

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._apply(self._sample_scale())
        return obs, info


class FixedDampingWrapper(DampingWrapper):
    """Fixed damping — used for baseline training and for all test environments."""

    def __init__(self, env, damping_scale = DEFAULT_DAMPING_SCALE):
        super().__init__(env)
        self.damping_scale = damping_scale

    def _sample_scale(self):
        return self.damping_scale


class CurriculumDampingWrapper(DampingWrapper):
    """
    Staged curriculum: damping range expands at fixed timestep boundaries.
    Stage transitions are driven by step count, not episode count, so the
    schedule is independent of episode length variability.
    """

    def __init__(self, env, rng):
        super().__init__(env)
        self.rng = rng
        self._stage = 0
        self._steps = 0
        self._boundaries = np.cumsum(STAGE_DURATIONS).tolist()

    def _sample_scale(self):
        return self.rng.uniform(*DAMPING_STAGES[self._stage])

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._steps += 1
        new_stage = min(
            sum(self._steps >= b for b in self._boundaries),
            len(DAMPING_STAGES) - 1,
        )
        if new_stage != self._stage:
            print(f"  [Curriculum] stage {self._stage} → {new_stage} at step {self._steps}")
            self._stage = new_stage
        return obs, reward, terminated, truncated, info


class FlatDampingWrapper(DampingWrapper):
    """
    Flat domain randomization: full damping range applied from step 0.
    No staging — this is the control condition to determine whether
    curriculum ordering itself provides benefit over mere variability.
    """

    def __init__(self, env, rng):
        super().__init__(env)
        self.rng = rng

    def _sample_scale(self):
        return self.rng.uniform(*FLAT_DAMPING_RANGE)
