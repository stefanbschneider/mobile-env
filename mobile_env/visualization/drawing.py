"""Draw an env's state with matplotlib, based on the data in ``snapshot.py``."""

from typing import Dict, Sequence, Tuple

import matplotlib.patheffects as pe
import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from mobile_env.core.util import BS_SYMBOL

TEXT_COLOR = "#1f2933"
MUTED_COLOR = "#5f6b7a"
GRID_COLOR = "#d5dae1"
RANGE_COLOR = "#2f5d8a"


def create_figure(map_width: float, map_height: float, dpi: float) -> Tuple[Figure, Dict]:
    """Figure without content and its axes, laid out for a map of the given size."""
    # inches per map unit, identical for x and y so that the map is not distorted: fit the
    # map into a 6 x 4.4 inch box but use at least 1.25 pixels per unit on large maps
    scale = max(min(6.0 / map_width, 4.4 / map_height), 1.25 / dpi)
    map_w, map_h = scale * map_width, scale * map_height

    # figure layout in inches: map (with legend below) on the left, side panel on the right
    margin, legend_h, gap, panel_w = 0.2, 0.55, 0.85, 3.0
    fx = margin + map_w + gap + panel_w + margin
    fy = max(margin + map_h + legend_h, 4.6)
    fig = Figure(figsize=(fx, fy), dpi=dpi, facecolor="white")

    def add_axes(left, bottom, width, height):
        return fig.add_axes((left / fx, bottom / fy, width / fx, height / fy))

    map_bottom = legend_h + (fy - margin - legend_h - map_h) / 2
    sim_ax = add_axes(margin, map_bottom, map_w, map_h)
    legend_ax = add_axes(margin, map_bottom - legend_h, map_w, legend_h)

    panel_x = margin + map_w + gap
    dash_h, chart_gap = 1.0, 0.4
    chart_h = (fy - margin - legend_h - dash_h - 2 * chart_gap) / 2
    dash_ax = add_axes(panel_x, fy - margin - dash_h, panel_w, dash_h)
    qoe_ax = add_axes(panel_x, legend_h + chart_h + chart_gap, panel_w, chart_h)
    conn_ax = add_axes(panel_x, legend_h, panel_w, chart_h)
    legend_ax.set_axis_off()

    axes = {
        "map": sim_ax,
        "legend": legend_ax,
        "dashboard": dash_ax,
        "utility": qoe_ax,
        "connected": conn_ax,
    }
    return fig, axes


def draw_map(ax, scene: Dict, frame: Dict) -> None:
    """Map with BSs, their ranges, UEs, and connections."""
    colormap = colormaps["RdYlGn"]
    stations = {bs["id"]: bs for bs in scene["stations"]}
    users = {ue["id"]: ue for ue in frame["users"]}

    for bs in stations.values():
        # plot BS ranges where UEs may connect or can receive a data rate of at least 1
        ax.fill(*zip(*bs["rate_range"]), color=RANGE_COLOR, alpha=0.07, linewidth=0, zorder=0)
        ax.plot(*zip(*bs["rate_range"]), color=RANGE_COLOR, alpha=0.6, linewidth=0.8, zorder=1)
        ax.plot(
            *zip(*bs["connection_range"]),
            color=RANGE_COLOR,
            alpha=0.4,
            linewidth=0.7,
            linestyle=(0, (4, 3)),
            zorder=1,
        )

    for link in frame["links"]:
        ue, bs = users[link["user"]], stations[link["station"]]
        # add thin dark borders to lines for visibility
        ax.plot(
            [ue["x"], bs["x"]],
            [ue["y"], bs["y"]],
            color=colormap(link["quality"]),
            path_effects=[
                pe.Stroke(linewidth=2.8, foreground=TEXT_COLOR),
                pe.Normal(),
            ],
            linewidth=1.8,
            zorder=2,
        )

    for bs in stations.values():
        # plot BS symbol and annotate it with the BS's label
        ax.plot(
            bs["x"],
            bs["y"],
            marker=BS_SYMBOL,
            markersize=21,
            markeredgewidth=0.1,
            color=TEXT_COLOR,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
            zorder=3,
        )
        ax.annotate(
            bs["label"],
            xy=(bs["x"], bs["y"]),
            xytext=(0, -13),
            ha="center",
            va="top",
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color=TEXT_COLOR,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
            zorder=3,
        )

    for ue in users.values():
        # plot UE by its utility
        color = colormap(ue["quality"])
        # use white labels on dark markers
        luminance = np.dot(color[:3], (0.299, 0.587, 0.114))

        # draw each marker together with its label, so overlapping UEs stay readable
        zorder = 4 + ue["id"] / (max(users) + 1)
        ax.scatter(
            ue["x"],
            ue["y"],
            s=120,
            color=color,
            edgecolors=TEXT_COLOR,
            linewidths=0.6,
            zorder=zorder,
        )
        ax.annotate(
            ue["id"],
            xy=(ue["x"], ue["y"]),
            ha="center",
            va="center_baseline",
            fontsize=7,
            color="white" if luminance < 0.45 else TEXT_COLOR,
            zorder=zorder,
        )

    # show the map's border but no ticks
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)

    ax.set_xlim([0, scene["width"]])
    ax.set_ylim([0, scene["height"]])
    ax.set_aspect("equal")


def draw_legend(ax) -> None:
    """Explain the map's colors and range outlines."""
    text = {"fontsize": 7, "color": MUTED_COLOR, "va": "center", "transform": ax.transAxes}
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    ax.text(0.0, 0.68, "Utility", **text)
    gradient = np.linspace(0, 1, 128)[np.newaxis]
    ax.imshow(gradient, cmap="RdYlGn", extent=(0.24, 0.55, 0.58, 0.78), aspect="auto")
    ax.text(0.22, 0.68, "low", ha="right", **text)
    ax.text(0.57, 0.68, "high", **text)

    ax.text(0.0, 0.25, "Range", **text)
    ax.plot([0.16, 0.24], [0.25, 0.25], color=RANGE_COLOR, alpha=0.6, linewidth=0.8)
    ax.text(0.26, 0.25, "data rate \u2265 1", **text)
    ax.plot([0.57, 0.65], [0.25, 0.25], color=RANGE_COLOR, alpha=0.6, lw=0.7, ls=(0, (4, 3)))
    ax.text(0.67, 0.25, "connection", **text)

    # imshow() changes the limits
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])


def draw_dashboard(ax, datarates: Sequence[float], utilities: Sequence[float]) -> None:
    """Current and average data rate and utility."""
    ax.set_axis_off()
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    muted = {"fontsize": 8, "color": MUTED_COLOR, "va": "center"}
    ax.text(0.68, 0.88, "Now", ha="right", **muted)
    ax.text(1.0, 0.88, "Mean so far", ha="right", **muted)

    rows = [
        ("Avg. data rate", f"{datarates[-1]:,.1f}", f"{np.mean(datarates):,.1f}"),
        ("Avg. utility", f"{utilities[-1]:.2f}", f"{np.mean(utilities):.2f}"),
    ]
    for y, (label, current, mean) in zip((0.56, 0.2), rows):
        ax.axhline(y + 0.18, color=GRID_COLOR, linewidth=0.8)
        ax.text(0.0, y, label, **muted)
        value = {"ha": "right", "va": "center", "color": TEXT_COLOR}
        ax.text(0.68, y, current, fontsize=11, fontweight="bold", **value)
        ax.text(1.0, y, mean, fontsize=9, **value)


def draw_history(
    ax, title: str, values: Sequence[float], ylim: Tuple[float, float], max_time: int
) -> None:
    """Plot a metric's development over the episode."""
    time = np.arange(len(values))
    ax.plot(time, values, linewidth=1.5, color=RANGE_COLOR, clip_on=False)
    ax.plot(time[-1], values[-1], marker="o", markersize=4, color=RANGE_COLOR, clip_on=False)

    ax.set_title(title, loc="left", fontsize=8, color=MUTED_COLOR, pad=5)
    ax.set_xlim([0.0, max_time])
    ax.set_ylim(ylim)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7, labelcolor=MUTED_COLOR, color=GRID_COLOR, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)


def draw_utility_history(ax, scene: Dict, utilities: Sequence[float]) -> None:
    bounds = scene["utility_bounds"]
    draw_history(ax, "Avg. utility", utilities, bounds, scene["max_time"])
    ax.tick_params(labelbottom=False)


def draw_connected_history(ax, scene: Dict, connected: Sequence[int]) -> None:
    draw_history(ax, "Connected users", connected, (0.0, scene["num_users"]), scene["max_time"])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.set_xlabel("Time step", fontsize=8, color=MUTED_COLOR)


def to_rgba(fig: Figure) -> np.ndarray:
    """Rasterize the figure to an array of shape (height, width, 4)."""
    canvas = FigureCanvas(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())


def draw_frame(scene: Dict, history: Sequence[Dict], frame: Dict, dpi: float) -> np.ndarray:
    """RGB image of a recorded frame, given the episode's frames up to that point."""
    fig, axes = create_figure(scene["width"], scene["height"], dpi)
    utilities = [past["mean_utility"] for past in history]

    draw_map(axes["map"], scene, frame)
    draw_legend(axes["legend"])
    draw_dashboard(axes["dashboard"], [past["mean_datarate"] for past in history], utilities)
    draw_utility_history(axes["utility"], scene, utilities)
    draw_connected_history(axes["connected"], scene, [past["connected"] for past in history])
    return to_rgba(fig)[:, :, :3]
