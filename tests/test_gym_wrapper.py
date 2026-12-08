import numpy as np
import pytest

from ai_governance_env.gym_wrapper import (
    ACTION_NAMES,
    OBS_DIM,
    OBS_FEATURE_NAMES,
    GovernanceGymEnv,
    build_action_template,
    explain_observation,
)


def test_gym_wrapper_spaces_and_all_five_actions():
    env = GovernanceGymEnv(difficulty="easy", seed=42)
    obs, info = env.reset(seed=42)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert env.action_space.n == 5
    assert len(OBS_FEATURE_NAMES) == OBS_DIM
    assert info == {}

    for action_id in range(5):
        vec, reward, terminated, truncated, step_info = env.step(action_id)
        assert vec.shape == (OBS_DIM,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert step_info["action_name"] == ACTION_NAMES[action_id]
        assert step_info["step_index"] == action_id + 1
        assert "regulatory_mode" in step_info
        assert "reward_components" in step_info

    rendered = env.render()
    assert "Step 5" in rendered
    env.close()


def test_explain_observation_maps_difficulty_one_hot():
    env = GovernanceGymEnv(difficulty="hard", seed=11)
    env.reset(seed=11)
    explained = explain_observation(env._current_obs, difficulty="hard")
    assert len(explained) == OBS_DIM
    assert explained["difficulty_easy"] == 0.0
    assert explained["difficulty_medium"] == 0.0
    assert explained["difficulty_hard"] == 1.0
    env.close()


def test_gym_wrapper_invalid_action_episode_summary_and_render():
    env = GovernanceGymEnv(difficulty="easy", seed=7)
    env.reset(seed=7)
    with pytest.raises(ValueError, match="Unknown action_id"):
        build_action_template(99, env._current_obs)

    terminated = truncated = False
    last_info = {}
    steps = 0
    while not (terminated or truncated) and steps < 105:
        _, _, terminated, truncated, last_info = env.step(4)
        steps += 1
    assert terminated or truncated
    assert "episode_summary" in last_info
    assert last_info["episode_summary"]["steps"] == steps
    rendered = env.render()
    assert "risk=" in rendered
    assert "ep_reward=" in rendered
    env.close()
