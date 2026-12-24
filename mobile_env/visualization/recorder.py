"""Record episodes and export them as interactive HTML page or animated GIF."""

import html
import json
from pathlib import Path
from typing import Dict, Iterator, List, Tuple, Union

import numpy as np
from PIL import Image

from mobile_env.core.util import BS_SYMBOL_SVG
from mobile_env.visualization import drawing
from mobile_env.visualization.snapshot import scene, snapshot

PLAYER_TEMPLATE = Path(__file__).with_name("player.html")


class EpisodeRecorder:
    """Records an env's latest episode, independent of its ``render_mode``.

    The recording is kept until the first step of the next episode, i.e., it is still available
    after a (possibly automatic) ``reset()``::

        env = gymnasium.make("mobile-medium-central-v0")
        recorder = EpisodeRecorder(env)
        # ... run an episode
        recorder.save_html("episode.html")
        recorder.save_gif("episode.gif")
    """

    def __init__(self, env):
        self.env = env.unwrapped
        if not hasattr(self.env, "recorder"):
            raise TypeError(f"Can only record mobile-env environments, not {self.env}.")

        self.scene: Dict = None
        self.frames: List[Dict] = []
        self._new_episode = False
        self.env.recorder = self

    def start_episode(self) -> None:
        """Called by the env on reset."""
        self._new_episode = True

    def record(self) -> None:
        """Called by the env after each time step."""
        if self._new_episode:
            self.frames = []
            self._new_episode = False
        if self.scene is None:
            self.scene = scene(self.env)
        self.frames.append(snapshot(self.env))

    def close(self) -> None:
        """Stop recording. What was recorded so far can still be exported."""
        if self.env.recorder is self:
            self.env.recorder = None

    def _check_recorded(self) -> None:
        if not self.frames:
            raise ValueError("Nothing recorded yet: run env.step() before exporting.")

    def save_html(self, path: Union[str, Path], title: str = "mobile-env episode") -> Path:
        """Export the episode as a single, self-contained page for interactive playback."""
        self._check_recorded()
        episode = {"scene": self.scene, "frames": self.frames, "station_icon": BS_SYMBOL_SVG}
        # "<" must not occur in embedded JSON since it could end the surrounding script tag
        data = json.dumps(episode, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")

        page = PLAYER_TEMPLATE.read_text(encoding="utf-8")
        page = page.replace("{{title}}", html.escape(title)).replace("{{episode}}", data)

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(page, encoding="utf-8")
        return path

    def save_gif(
        self,
        path: Union[str, Path],
        steps_per_second: float = 10,
        frames_per_step: int = 1,
        dpi: float = 80,
        colors: int = 128,
    ) -> Path:
        """Export the episode as animated GIF.

        :param steps_per_second: Playback speed in time steps per second.
        :param frames_per_step: Images per time step. With more than one, UEs move smoothly
            in between time steps, but exporting takes longer and the file gets larger.
        :param dpi: Resolution; the image is around 8 inches wide.
        :param colors: Size of the color palette; fewer colors lead to smaller files.
        """
        self._check_recorded()
        if frames_per_step < 1:
            raise ValueError("frames_per_step must be at least 1.")
        # GIFs only support multiples of 10ms; browsers slow down anything below 20ms
        duration = 10 * round(100 / (steps_per_second * frames_per_step))
        if duration < 20:
            raise ValueError("GIFs support at most 50 images (steps x frames) per second.")

        def images() -> Iterator[Image.Image]:
            for history, frame in self._interpolate(frames_per_step):
                yield Image.fromarray(drawing.draw_frame(self.scene, history, frame, dpi))

        # share one palette among all images, otherwise colors flicker; the legend's color
        # gradient is part of every image, hence any of them contains all relevant colors
        last = Image.fromarray(drawing.draw_frame(self.scene, self.frames, self.frames[-1], dpi))
        palette = last.quantize(colors=colors)
        quantized = [img.quantize(palette=palette, dither=Image.Dither.NONE) for img in images()]

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        quantized[0].save(
            path,
            format="GIF",
            save_all=True,
            append_images=quantized[1:],
            # pause at the end of the episode before starting over
            duration=[duration] * (len(quantized) - 1) + [1000],
            loop=0,
            optimize=True,
        )
        return path

    def _interpolate(self, frames_per_step: int) -> Iterator[Tuple[List[Dict], Dict]]:
        """Yield all images' frame and its history, with UEs moving between time steps."""
        for idx, frame in enumerate(self.frames):
            history = self.frames[: idx + 1]
            yield history, frame

            if idx + 1 == len(self.frames):
                return

            upcoming = {ue["id"]: ue for ue in self.frames[idx + 1]["users"]}
            for frac in np.arange(1, frames_per_step) / frames_per_step:
                users = []
                for ue in frame["users"]:
                    target = upcoming.get(ue["id"], ue)
                    x = ue["x"] + frac * (target["x"] - ue["x"])
                    y = ue["y"] + frac * (target["y"] - ue["y"])
                    users.append({**ue, "x": x, "y": y})
                yield history, {**frame, "users": users}
