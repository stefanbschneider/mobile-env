"""Tests for recording episodes and exporting them as HTML and GIF."""

import json
import re

import gymnasium
import numpy as np
import pytest
from PIL import Image

# importing mobile_env automatically registers the predefined scenarios in Gym
import mobile_env  # noqa: F401
from mobile_env.core.arrival import Arrival
from mobile_env.scenarios.registry import handlers
from mobile_env.visualization import EpisodeRecorder, drawing


def run(env, steps: int):
    env.reset()
    for _ in range(steps):
        env.step(env.action_space.sample())


@pytest.fixture
def recorder():
    env = gymnasium.make("mobile-small-central-v0")
    recorder = EpisodeRecorder(env)
    run(env, steps=4)
    return recorder


def load_episode(path):
    page = path.read_text(encoding="utf-8")
    assert "{{" not in page
    data = re.search(r'<script type="application/json" id="episode">(.*?)</script>', page)
    return json.loads(data.group(1))


@pytest.mark.parametrize("handler", list(handlers.keys()))
def test_frames_match_env(handler: str):
    env = gymnasium.make(f"mobile-small-{handler}-v0")
    recorder = EpisodeRecorder(env)
    run(env, steps=3)

    core = env.unwrapped
    assert [frame["time"] for frame in recorder.frames] == [1, 2, 3]
    frame = recorder.frames[-1]
    assert {(ue["id"], ue["x"], ue["y"]) for ue in frame["users"]} == {
        (ue.ue_id, round(ue.x, 2), round(ue.y, 2)) for ue in core.active
    }
    assert {(link["station"], link["user"]) for link in frame["links"]} == {
        (bs.bs_id, ue.ue_id) for bs, ues in core.connections.items() for ue in ues
    }
    assert frame["mean_utility"] == core.monitor.scalar_results["mean utility"][-1]


def test_keeps_episode_until_next_one_starts(recorder):
    env = recorder.env
    env.reset()
    assert len(recorder.frames) == 4
    env.step(env.action_space.sample())
    assert len(recorder.frames) == 1

    recorder.close()
    env.step(env.action_space.sample())
    assert len(recorder.frames) == 1


class LateArrival(Arrival):
    """No UE is active during the first time steps."""

    def arrival(self, ue):
        return 3

    def departure(self, ue):
        return self.ep_time


def test_records_skipped_time_steps(tmp_path):
    """A single env.step() skips ahead while no UE is active; the recording must not."""
    # gymnasium's checker doesn't support that observations only contain active UEs
    env = gymnasium.make(
        "mobile-small-ma-v0",
        config={"arrival": LateArrival, "handler": handlers["ma"]},
        disable_env_checker=True,
    )
    recorder = EpisodeRecorder(env)
    env.reset()
    env.step({})

    assert len(recorder.frames) > 1
    assert [frame["time"] for frame in recorder.frames] == list(range(1, len(recorder.frames) + 1))
    # without UEs, the utility is at its (scaled) lower bound
    assert recorder.frames[0]["users"] == []
    assert recorder.frames[0]["mean_utility"] == -1.0
    recorder.save_html(tmp_path / "episode.html")
    recorder.save_gif(tmp_path / "episode.gif")


class Staggered(Arrival):
    """UE 0 departs when UE 1 arrives; the others are always active."""

    def arrival(self, ue):
        return 2 if ue.ue_id == 1 else 0

    def departure(self, ue):
        return 2 if ue.ue_id == 0 else self.ep_time


def test_frames_show_active_users():
    """Users show up right when they arrive and vanish right when they depart."""
    env = gymnasium.make(
        "mobile-small-ma-v0",
        config={"arrival": Staggered, "handler": handlers["ma"]},
        disable_env_checker=True,
    )
    recorder = EpisodeRecorder(env)
    env.reset()
    for _ in range(4):
        env.step({ue.ue_id: 1 for ue in env.unwrapped.active})
        users = {ue["id"]: ue for ue in recorder.frames[-1]["users"]}
        assert list(users) == [ue.ue_id for ue in env.unwrapped.active]
        assert {link["user"] for link in recorder.frames[-1]["links"]} <= users.keys()

        if len(recorder.frames) == 3:
            # just arrived, i.e., without data rate so far
            assert users[1]["utility"] == -1.0
            assert users[1]["quality"] == 0.0


def test_mean_utility_without_users_is_scaled():
    """Also if the unscaled lower bound is a valid scaled utility."""
    env = gymnasium.make(
        "mobile-small-ma-v0",
        config={
            "arrival": LateArrival,
            "handler": handlers["ma"],
            "utility_params": {"lower": 0},
        },
        disable_env_checker=True,
    )
    recorder = EpisodeRecorder(env)
    env.reset()
    env.step({})
    assert recorder.frames[0]["mean_utility"] == -1.0
    assert env.unwrapped.monitor.scalar_results["mean utility"][0] == -1.0


def test_save_html(recorder, tmp_path):
    path = recorder.save_html(tmp_path / "new" / "episode.html", title="<b>A & B</b>")
    assert "<title>&lt;b&gt;A &amp; B&lt;/b&gt;</title>" in path.read_text(encoding="utf-8")

    episode = load_episode(path)
    assert episode["frames"] == recorder.frames
    assert episode["scene"] == recorder.scene


@pytest.mark.parametrize("frames_per_step", [1, 3])
def test_save_gif(recorder, tmp_path, frames_per_step: int):
    path = recorder.save_gif(
        tmp_path / "episode.gif", steps_per_second=5, frames_per_step=frames_per_step
    )
    with Image.open(path) as gif:
        # no images are added after the last time step
        assert gif.n_frames == 3 * frames_per_step + 1
        assert gif.info["duration"] == pytest.approx(200 / frames_per_step, abs=5)


def test_gif_colors(recorder, tmp_path):
    """The palette covers small colorful areas and keeps the background white."""
    path = recorder.save_gif(tmp_path / "episode.gif")
    expected = drawing.draw_frame(recorder.scene, recorder.frames, recorder.frames[-1], dpi=80)
    with Image.open(path) as gif:
        gif.seek(gif.n_frames - 1)
        actual = np.asarray(gif.convert("RGB"))

    assert (actual[0, 0] == 255).all()
    error = np.abs(actual.astype(int) - expected.astype(int))
    assert error.max() < 60


def test_interpolation_moves_users_only(recorder):
    images = [frame for _, frame in recorder._interpolate(2)]
    first, between, second = images[:3]
    for ue, middle, target in zip(first["users"], between["users"], second["users"]):
        assert middle["x"] == pytest.approx(np.mean([ue["x"], target["x"]]))
        assert middle["y"] == pytest.approx(np.mean([ue["y"], target["y"]]))
        assert middle["utility"] == ue["utility"]


def test_invalid_usage(tmp_path):
    with pytest.raises(TypeError):
        EpisodeRecorder(gymnasium.make("CartPole-v1"))

    recorder = EpisodeRecorder(gymnasium.make("mobile-small-central-v0"))
    with pytest.raises(ValueError, match="Nothing recorded"):
        recorder.save_html(tmp_path / "episode.html")

    run(recorder.env, steps=1)
    with pytest.raises(ValueError, match="at most 50"):
        recorder.save_gif(tmp_path / "episode.gif", steps_per_second=30, frames_per_step=4)
