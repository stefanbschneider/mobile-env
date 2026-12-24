"""Render the maps of all predefined scenarios for the docs.

Every UE connects to its closest base station and keeps its connections while moving.

Usage::

    python docs/scripts/render_scenarios.py
"""

import argparse
from pathlib import Path

import gymnasium
from matplotlib.figure import Figure

import mobile_env  # noqa: F401
from mobile_env.scenarios.registry import scenarios
from mobile_env.visualization import EpisodeRecorder, drawing

# same scale for all scenarios
INCHES_PER_UNIT = 0.02


def closest_station_action(core) -> list[int]:
    """Connect UEs to their closest station; 0 changes nothing, others toggle a connection."""
    actions = []
    for ue in core.users.values():
        closest = min(core.stations.values(), key=lambda bs: bs.point.distance(ue.point))
        connected = ue in core.connections[closest]
        actions.append(core.NOOP_ACTION if connected else closest.bs_id + 1)
    return actions


def render(scenario: str, steps: int, path: Path) -> None:
    env = gymnasium.make(f"mobile-{scenario}-central-v0")
    recorder = EpisodeRecorder(env)
    env.reset()
    for _ in range(steps):
        env.step(closest_station_action(env.unwrapped))

    scene = recorder.scene
    size = (INCHES_PER_UNIT * scene["width"], INCHES_PER_UNIT * scene["height"])
    fig = Figure(figsize=size, facecolor="white")
    drawing.draw_map(fig.add_axes((0.005, 0.005, 0.99, 0.99)), scene, recorder.frames[-1])
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/images"))
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()

    for scenario in scenarios:
        render(scenario, args.steps, args.out / f"{scenario}.png")


if __name__ == "__main__":
    main()
