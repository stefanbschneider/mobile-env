"""Tests for MComCore.render(), covering both the 'rgb_array' and 'human' render modes."""

import gymnasium
import numpy as np
import pytest

# importing mobile_env automatically registers the predefined scenarios in Gym
import mobile_env  # noqa: F401
from mobile_env.scenarios.registry import handlers, scenarios


def test_render_fps_metadata():
    """The pygame clock in human-mode rendering is paced by metadata['render_fps']."""
    env = gymnasium.make("mobile-small-central-v0")
    render_fps = env.unwrapped.metadata["render_fps"]
    assert isinstance(render_fps, int)
    assert render_fps > 0


@pytest.mark.parametrize("scenario", list(scenarios.keys()))
@pytest.mark.parametrize("handler", list(handlers.keys()))
def test_render_rgb_array(scenario: str, handler: str):
    """render() returns a stable-shaped RGB frame at every step, before and after the first one."""
    env_name = f"mobile-{scenario}-{handler}-v0"
    env = gymnasium.make(env_name, render_mode="rgb_array")
    obs, info = env.reset(seed=0)

    # before the first step() (env.unwrapped.time == 0), render_simulation()/render_dashboard()
    # are skipped, but render() still returns a (blank) frame of the right shape
    frame_shape = env.render().shape
    done = False
    for _ in range(5):
        if done:
            break
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        frame = env.render()
        assert frame.dtype == np.uint8
        assert frame.ndim == 3 and frame.shape[2] == 3
        # consecutive frames of the same episode must have the same size
        assert frame.shape == frame_shape

    env.close()


def test_render_human_mode_headless(monkeypatch):
    """human-mode rendering (incl. the render_fps-paced pygame clock) runs headlessly."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    env = gymnasium.make("mobile-small-central-v0", render_mode="human")
    obs, info = env.reset(seed=0)

    for _ in range(3):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        # must not raise, e.g. from the clock.tick() call added for smoother playback
        env.render()

    env.close()


def render_axes(monkeypatch, env, method: str):
    """Render the env's current state and return the axis passed to the given render method."""
    axes = []
    original = getattr(env.unwrapped, method)

    def spy(ax):
        axes.append(ax)
        original(ax)

    monkeypatch.setattr(env.unwrapped, method, spy)
    env.render()
    return axes[0]


@pytest.mark.parametrize("scenario", list(scenarios.keys()))
def test_render_map_not_distorted(monkeypatch, scenario: str):
    """The map uses the same scale for x and y, also if it isn't square."""
    env = gymnasium.make(f"mobile-{scenario}-central-v0", render_mode="rgb_array")
    env.reset(seed=0)
    env.step(env.action_space.sample())

    ax = render_axes(monkeypatch, env, "render_simulation")
    core = env.unwrapped
    assert ax.bbox.width / ax.bbox.height == pytest.approx(core.width / core.height)


def test_render_utility_axis_matches_scaled_utility(monkeypatch):
    """The utility chart's axis has the same scale as the (scaled) utility plotted on it."""
    env = gymnasium.make("mobile-small-central-v0", render_mode="rgb_array")
    env.reset(seed=0)
    env.step(env.action_space.sample())

    ax = render_axes(monkeypatch, env, "render_mean_utility")
    assert ax.get_ylim() == (-1.0, 1.0)


def test_isolines_use_configured_ue():
    """Ranges reflect the configured UEs, not the default ones."""

    def max_range(config):
        core = gymnasium.make("mobile-small-central-v0", config=config).unwrapped
        ranges = []
        for bs, (xs, ys) in core.bs_isolines(0.0).items():
            assert min(xs) >= 0 and max(xs) <= core.width
            assert min(ys) >= 0 and max(ys) <= core.height
            ranges.append(np.hypot(np.array(xs) - bs.x, np.array(ys) - bs.y).max())
        return max(ranges)

    assert max_range({"ue": {"snr_tr": 2e-6}}) < 0.6 * max_range({})
