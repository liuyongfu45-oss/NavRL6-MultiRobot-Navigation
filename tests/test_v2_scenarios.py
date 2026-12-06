"""Unit tests for the second reference-video batch (``*_v2`` scenarios)."""

import numpy as np
import pytest

from navrl6 import config, scenarios
from navrl6.environment import MultiRobotNavEnv
from navrl6.record_v2 import V2_VIDEOS


@pytest.mark.parametrize(
    "alias, base, n_static, n_dynamic",
    [
        ("static_v2", "static", 15, 0),
        ("dynamic_v2", "dynamic", 0, 15),
        ("mixed_v2", "mixed", config.N_STATIC_MIXED, config.N_DYNAMIC_MIXED),
    ],
)
def test_v2_alias_maps_to_base_scenario(alias, base, n_static, n_dynamic):
    env = MultiRobotNavEnv(scenario=alias)
    assert env.base_scenario == base
    assert env.variant == "v2"
    assert len(env.static_obstacles()) == n_static
    assert len(env.dynamic_obstacles()) == n_dynamic


def test_v2_horizon_is_200_steps():
    for alias in scenarios.SCENARIOS_V2:
        env = MultiRobotNavEnv(scenario=alias)
        assert env.horizon == config.MAX_STEPS_V2 == 200

    base_env = MultiRobotNavEnv(scenario="static")
    assert base_env.horizon == config.MAX_STEPS == 160


def test_v2_default_seed_matches_reference_video():
    for alias in scenarios.SCENARIOS_V2:
        env = MultiRobotNavEnv(scenario=alias)
        assert env.seed == config.V2_SEEDS[env.base_scenario]


def test_explicit_seed_overrides_v2_default():
    env = MultiRobotNavEnv(scenario="static_v2", seed=42)
    assert env.seed == 42


def test_v2_layout_is_reproducible():
    a = MultiRobotNavEnv(scenario="mixed_v2")
    b = MultiRobotNavEnv(scenario="mixed_v2")
    for oa, ob in zip(a.obstacles, b.obstacles):
        np.testing.assert_allclose(oa.position, ob.position)


def test_v2_reset_keeps_horizon_and_seed():
    env = MultiRobotNavEnv(scenario="dynamic_v2")
    env.reset()
    assert env.horizon == 200
    assert env.seed == config.V2_SEEDS["dynamic"]


def test_v2_video_list_has_three_entries():
    assert len(V2_VIDEOS) == 3
    names = [filename for _, filename in V2_VIDEOS]
    assert names == [
        "NavRL6_S1_Static_v2.mp4",
        "NavRL6_S2_Dynamic_v2.mp4",
        "NavRL6_S3_Mixed_v2.mp4",
    ]


def test_unknown_scenario_still_raises():
    with pytest.raises(ValueError):
        MultiRobotNavEnv(scenario="rainy_v2", seed=0)
