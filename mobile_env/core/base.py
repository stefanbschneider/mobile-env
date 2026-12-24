import string
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple

import gymnasium
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pygame
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from pygame import Surface

from mobile_env.core import metrics
from mobile_env.core.arrival import NoDeparture
from mobile_env.core.channels import OkumuraHata
from mobile_env.core.entities import BaseStation, UserEquipment
from mobile_env.core.logging import Monitor
from mobile_env.core.movement import RandomWaypointMovement
from mobile_env.core.schedules import ResourceFair
from mobile_env.core.util import BS_SYMBOL, deep_dict_merge
from mobile_env.core.utilities import BoundedLogUtility
from mobile_env.handlers.central import MComCentralHandler
from mobile_env.handlers.handler import Handler

# colors used for rendering
TEXT_COLOR = "#1f2933"
MUTED_COLOR = "#5f6b7a"
GRID_COLOR = "#d5dae1"
RANGE_COLOR = "#2f5d8a"


class MComCore(gymnasium.Env):
    NOOP_ACTION = 0
    # rendering redraws the whole matplotlib figure from scratch (~100-450ms depending on
    # scenario size), so this is a realistic cap rather than an arbitrary "smooth video" number;
    # see clock.tick() in render() below
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 10}

    def __init__(
        self,
        stations: list[BaseStation],
        users: list[UserEquipment],
        config={},
        render_mode=None,
    ):
        super().__init__()

        self.render_mode = render_mode
        assert render_mode in self.metadata["render_modes"] + [None]

        # set unspecified parameters to default configuration
        config = deep_dict_merge(self.default_config(), config)
        config = self.seeding(config)

        self.width, self.height = config["width"], config["height"]
        self.seed = config["seed"]
        self.reset_rng_episode = config["reset_rng_episode"]

        # let UEs move across the whole map unless configured otherwise. This can't be part of
        # default_config() since scenarios and users set the map size only afterwards
        config["movement_params"].setdefault("width", self.width)
        config["movement_params"].setdefault("height", self.height)

        # set up arrival pattern, channel, movement, etc.
        self.arrival = config["arrival"](**config["arrival_params"])
        self.channel = config["channel"](**config["channel_params"])
        self.scheduler = config["scheduler"](**config["scheduler_params"])
        self.movement = config["movement"](**config["movement_params"])
        self.utility = config["utility"](**config["utility_params"])

        # define parameters that track the simulation's progress
        self.EP_MAX_TIME = config["EP_MAX_TIME"]
        self.time = None
        self.closed = False

        # defines the simulation's overall basestations and UEs
        self.stations = {bs.bs_id: bs for bs in stations}
        self.users = {ue.ue_id: ue for ue in users}
        self.NUM_STATIONS = len(self.stations)
        self.NUM_USERS = len(self.users)

        # define sizes of base feature set that can or cannot be observed
        self.feature_sizes = {
            "connections": self.NUM_STATIONS,
            "snrs": self.NUM_STATIONS,
            "utility": 1,
            "bcast": self.NUM_STATIONS,
            "stations_connected": self.NUM_STATIONS,
        }

        # set object that handles calls to action(), reward() & observation()
        # set action & observation space according to handler
        self.handler: Handler = config["handler"]
        self.action_space = self.handler.action_space(self)
        self.observation_space = self.handler.observation_space(self)

        # stores what UEs are currently active, i.e., request service
        self.active: List[UserEquipment] = None
        # stores what downlink connections between BSs and UEs are active
        self.connections: Dict[BaseStation, Set[UserEquipment]] = None
        # stores datarate of downlink connections between UEs and BSs
        self.datarates: Dict[Tuple[BaseStation, UserEquipment], float] = None
        # stores each UE's (scaled) utility
        self.utilities: Dict[UserEquipment, float] = None
        # define RNG (as of now: unused)
        self.rng = None

        # parameters for pygame visualization
        self.window = None
        self.clock = None
        self.conn_isolines = None
        self.mb_isolines = None
        # UE config used to compute the isolines
        self.ue_config = config["ue"]

        # add metrics required for visualization & set up monitor
        config["metrics"]["scalar_metrics"].update(
            {
                "number connections": metrics.number_connections,
                "number connected": metrics.number_connected,
                "mean utility": metrics.mean_utility,
                "mean datarate": metrics.mean_datarate,
            }
        )
        self.monitor = Monitor(**config["metrics"])

    @classmethod
    def default_config(cls):
        """Set default configuration of environment dynamics."""
        # set up configuration of environment
        width, height = 200, 200
        ep_time = 100
        config = {
            # environment parameters:
            "width": width,
            "height": height,
            "EP_MAX_TIME": ep_time,
            "seed": 0,
            "reset_rng_episode": False,
            # used simulation models:
            "arrival": NoDeparture,
            "channel": OkumuraHata,
            "scheduler": ResourceFair,
            "movement": RandomWaypointMovement,
            "utility": BoundedLogUtility,
            "handler": MComCentralHandler,
            # default cell config
            "bs": {"bw": 9e6, "freq": 2500, "tx": 30, "height": 50},
            # default UE config
            "ue": {
                "velocity": 1.5,
                "snr_tr": 2e-8,
                "noise": 1e-9,
                "height": 1.5,
            },
        }

        # set up default configuration parameters for arrival pattern, ...
        aparams = {"ep_time": ep_time, "reset_rng_episode": False}
        config.update({"arrival_params": aparams})
        config.update({"channel_params": {}})
        config.update({"scheduler_params": {}})
        # the movement area's width and height default to the map size, see __init__()
        mparams = {"reset_rng_episode": False}
        config.update({"movement_params": mparams})
        uparams = {"lower": -20, "upper": 20, "coeffs": (10, 0, 10)}
        config.update({"utility_params": uparams})

        # set up default configuration for tracked metrics
        config.update(
            {
                "metrics": {
                    "scalar_metrics": {},
                    "ue_metrics": {},
                    "bs_metrics": {},
                }
            }
        )

        return config

    @classmethod
    def seeding(cls, config):
        """Return config with updated and rotated seeds."""

        seed = config["seed"]
        keys = [
            "arrival_params",
            "channel_params",
            "scheduler_params",
            "movement_params",
            "utility_params",
        ]
        for num, key in enumerate(keys):
            if key not in config:
                config[key] = {}
            config[key]["seed"] = seed + num + 1

        return config

    def reset(self, *, seed=None, options=None):
        """Reset env to starting state. Return the initial obs and info."""
        super().reset(seed=seed)

        # reset time
        self.time = 0.0

        # set seed
        if seed is not None:
            self.seeding({"seed": seed})

        # initialize RNG or reset (if necessary on episode end)
        if self.reset_rng_episode or self.rng is None:
            self.rng = np.random.default_rng(self.seed)

        # extra options currently not supported
        if options is not None and options != {}:
            raise NotImplementedError("Passing extra options on env.reset() is not supported.")

        # reset state kept by arrival pattern, channel, scheduler, etc.
        self.arrival.reset()
        self.channel.reset()
        self.scheduler.reset()
        self.movement.reset()
        self.utility.reset()

        # generate new arrival and exit times for UEs
        for ue in self.users.values():
            ue.stime = self.arrival.arrival(ue)
            ue.extime = self.arrival.departure(ue)

        # generate new initial positons of UEs
        for ue in self.users.values():
            ue.x, ue.y = self.movement.initial_position(ue)

        # initially not all UEs request downlink connections (service)
        self.active = [ue for ue in self.users.values() if ue.stime <= 0]
        self.active = sorted(self.active, key=lambda ue: ue.ue_id)

        # reset established downlink connections (default empty set)
        self.connections = defaultdict(set)
        # reset connections' data rates (defaults set to 0.0)
        self.datarates = defaultdict(float)
        # reset UEs' utilities
        self.utilities = {}

        # set time of last UE's departure
        self.max_departure = max(ue.extime for ue in self.users.values())

        # reset episode's results of metrics tracked by the monitor
        self.monitor.reset()

        # check if handler is applicable to mobile scenario
        # NOTE: e.g. fails if the central handler is used,
        # although the number of UEs changes
        self.handler.check(self)

        # info
        info = self.handler.info(self)
        # store latest monitored results in `info` dictionary
        info = {**info, **self.monitor.info()}

        return self.handler.observation(self), info

    def apply_action(self, action: int, ue: UserEquipment) -> None:
        """Connect or disconnect `ue` to/from basestation `action`."""
        # do not apply update to connections if NOOP_ACTION is selected
        if action == self.NOOP_ACTION or ue not in self.active:
            return

        bs = self.stations[action - 1]
        # disconnect to basestation if user equipment already connected
        if ue in self.connections[bs]:
            self.connections[bs].remove(ue)

        # establish connection if user equipment not connected but reachable
        elif self.check_connectivity(bs, ue):
            self.connections[bs].add(ue)

    def check_connectivity(self, bs: BaseStation, ue: UserEquipment) -> bool:
        """Connection can be established if SNR exceeds threshold of UE."""
        snr = self.channel.snr(bs, ue)
        return snr > ue.snr_threshold

    def available_connections(self, ue: UserEquipment) -> Set:
        """Returns set of what base stations users could connect to."""
        stations = self.stations.values()
        return {bs for bs in stations if self.check_connectivity(bs, ue)}

    def update_connections(self) -> None:
        """Release connections where BS and UE moved out-of-range."""
        connections = {
            bs: set(ue for ue in ues if self.check_connectivity(bs, ue))
            for bs, ues in self.connections.items()
        }
        self.connections.clear()
        self.connections.update(connections)

    def step(self, actions: Dict[int, int]):
        assert not self.time_is_up, "step() called on terminated episode"

        # apply handler to transform actions to expected shape
        actions = self.handler.action(self, actions)

        # release established connections that moved e.g. out-of-range
        self.update_connections()

        # TODO: add penalties for changing connections?
        for ue_id, action in actions.items():
            self.apply_action(action, self.users[ue_id])

        # update connections' data rates after re-scheduling
        self.datarates = {}
        for bs in self.stations.values():
            drates = self.station_allocation(bs)
            self.datarates.update(drates)

        # update macro (aggregated) data rates for each UE
        self.macro = self.macro_datarates(self.datarates)

        # compute utilities from UEs' data rates & log its mean value
        self.utilities = {ue: self.utility.utility(self.macro[ue]) for ue in self.active}

        # scale utilities to range [-1, 1] before computing rewards
        self.utilities = {ue: self.utility.scale(util) for ue, util in self.utilities.items()}

        # compute rewards from utility for each UE
        # method is defined by handler according to strategy pattern
        rewards = self.handler.reward(self)

        # evaluate metrics and update tracked metrics given the core simulation
        self.monitor.update(self)

        # move user equipments around; update positions of UEs
        for ue in self.active:
            ue.x, ue.y = self.movement.move(ue)

        # terminate existing connections for exiting UEs
        leaving = set([ue for ue in self.active if ue.extime <= self.time])
        for bs, ues in self.connections.items():
            self.connections[bs] = ues - leaving

        # update list of active UEs & add those that begin to request service
        self.active = sorted(
            [ue for ue in self.users.values() if ue.extime > self.time and ue.stime <= self.time],
            key=lambda ue: ue.ue_id,
        )

        # update the data rate of each (BS, UE) connection after movement
        for bs in self.stations.values():
            drates = self.station_allocation(bs)
            self.datarates.update(drates)

        # update internal time of environment
        self.time += 1

        # check whether episode is done & close the environment
        if self.time_is_up and self.window:
            self.close()

        # do not invoke next step on policies before at least one UE is active
        if not self.active and not self.time_is_up:
            return self.step({})

        # compute observations for next step and information
        # methods are defined by handler according to strategy pattern
        # NOTE: compute observations after proceeding in time (may skip ahead)
        observation = self.handler.observation(self)
        info = self.handler.info(self)

        # store latest monitored results in `info` dictionary
        info = {**info, **self.monitor.info()}

        # there is not natural episode termination, just limited time
        # terminated is always False and truncated is True once time is up
        terminated = False
        truncated = self.time_is_up

        return observation, rewards, terminated, truncated, info

    @property
    def time_is_up(self):
        """Return true after max. time steps or once last UE departed."""
        return self.time >= min(self.EP_MAX_TIME, self.max_departure)

    def macro_datarates(self, datarates):
        """Compute aggregated UE data rates given all its connections."""
        ue_datarates = Counter()
        for (bs, ue), datarate in self.datarates.items():
            ue_datarates.update({ue: datarate})
        return ue_datarates

    def station_allocation(self, bs) -> Dict:
        """Schedule BS's resources (e.g. phy. res. blocks) to connected UEs."""
        conns = self.connections[bs]

        # compute SNR & max. data rate for each connected user equipment
        snrs = [self.channel.snr(bs, ue) for ue in conns]

        # UE's max. data rate achievable when BS schedules all resources to it
        max_allocation = [self.channel.datarate(bs, ue, snr) for snr, ue in zip(snrs, conns)]

        # BS shares resources among connected user equipments
        rates = self.scheduler.share(bs, max_allocation)

        return {(bs, ue): rate for ue, rate in zip(conns, rates)}

    def station_utilities(self) -> Dict[BaseStation, UserEquipment]:
        """Compute average utility of UEs connected to the basestation."""
        # set utility of BS with no active connections (idle BS) to
        # (scaled) lower utility bound
        idle = self.utility.scale(self.utility.lower)

        util = {
            bs: sum(self.utilities[ue] for ue in self.connections[bs]) / len(self.connections[bs])
            if self.connections[bs]
            else idle
            for bs in self.stations.values()
        }

        return util

    def bs_isolines(self, drate: float) -> Dict:
        """Isolines where UEs could still receive `drate` max. data rate."""
        isolines = {}

        for bs in self.stations.values():
            isolines[bs] = self.channel.isoline(
                bs, self.ue_config, (self.width, self.height), drate
            )

        return isolines

    def features(self) -> Dict[int, Dict[str, np.ndarray]]:
        # fix ordering of BSs for observations
        stations = sorted([bs for bs in self.stations.values()], key=lambda bs: bs.bs_id)

        # compute average utility of each basestation's connections
        bs_utilities = self.station_utilities()

        def ue_features(ue: UserEquipment):
            """Define local observation vector for UEs."""
            # (1) observation of current connections
            # encodes UE's connections as one-hot vector
            connections = [bs for bs in stations if ue in self.connections[bs]]
            onehot = np.zeros(self.NUM_STATIONS, dtype=np.float32)
            onehot[[bs.bs_id for bs in connections]] = 1

            # (2) (normalized) SNR between UE to each BS
            snrs = [self.channel.snr(bs, ue) for bs in stations]
            maxsnr = max(snrs)
            snrs = np.asarray([snr / maxsnr for snr in snrs], dtype=np.float32)

            # (3) include normalized utility of UE
            utility = (
                self.utilities[ue]
                if ue in self.utilities
                else self.utility.scale(self.utility.lower)
            )
            utility = np.asarray([utility], dtype=np.float32)

            # (4) receive broadcast of average BS utilities of BSs in range
            # if broadcast is not received, set utility to lower bound
            idle = self.utility.scale(self.utility.lower)
            util_bcast = {
                bs: util if self.check_connectivity(bs, ue) else idle
                for bs, util in bs_utilities.items()
            }
            util_bcast = np.asarray([util_bcast[bs] for bs in stations], dtype=np.float32)

            # (5) receive broadcast of (normalized) connected UE count
            # if broadcast is not received, set UE connection count to zero
            def num_connected(bs):
                if self.check_connectivity(bs, ue):
                    return len(self.connections[bs])
                return 0.0

            stations_connected = [num_connected(bs) for bs in stations]

            # normalize by the max. number of connections
            total = max(1, sum(stations_connected))
            stations_connected = np.asarray(
                [num / total for num in stations_connected], dtype=np.float32
            )

            return {
                "connections": onehot,
                "snrs": snrs,
                "utility": utility,
                "bcast": util_bcast,
                "stations_connected": stations_connected,
            }

        def dummy_features(ue):
            """Define dummy observation for non-active UEs."""
            onehot = np.zeros(self.NUM_STATIONS, dtype=np.float32)
            snrs = np.zeros(self.NUM_STATIONS, dtype=np.float32)
            utility = np.asarray([self.utility.scale(self.utility.lower)], dtype=np.float32)
            idle = self.utility.scale(self.utility.lower)
            util_bcast = idle * np.ones(self.NUM_STATIONS, dtype=np.float32)
            num_connected = np.ones(self.NUM_STATIONS, dtype=np.float32)

            return {
                "connections": onehot,
                "snrs": snrs,
                "utility": utility,
                "bcast": util_bcast,
                "stations_connected": num_connected,
            }

        # define dummy observations for non-active UEs
        idle_ues = set(self.users.values()) - set(self.active)
        obs = {ue.ue_id: dummy_features(ue) for ue in idle_ues}
        obs.update({ue.ue_id: ue_features(ue) for ue in self.active})

        return obs

    def render(self) -> None:
        mode = self.render_mode

        # do not continue rendering once environment has been closed
        if self.closed:
            return

        # calculate isoline contours for BSs' connectivity range
        if self.conn_isolines is None:
            self.conn_isolines = self.bs_isolines(0.0)
        # calculate isoline contours for BSs' range for a data rate of 1
        if self.mb_isolines is None:
            self.mb_isolines = self.bs_isolines(1.0)

        # set up matplotlib figure & axis configuration
        # build the Figure directly (bypassing pyplot's stateful, GUI-backend-selecting
        # plt.figure()) since it's immediately wrapped in an explicit Agg canvas below anyway;
        # this also sidesteps environments where the GUI backend is broken/unavailable
        dpi = plt.rcParams["figure.dpi"]
        # inches per map unit, identical for x and y so that the map is not distorted: fit the
        # map into a 6 x 4.4 inch box but use at least 1.25 pixels per unit on large maps
        scale = max(min(6.0 / self.width, 4.4 / self.height), 1.25 / dpi)
        map_w, map_h = scale * self.width, scale * self.height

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

        # render simulation, metrics and score if step() was called
        # i.e. this prevents rendering in the sequential environment before
        # the first round-robin of actions is finalized
        if self.time > 0:
            self.render_simulation(sim_ax)
            self.render_legend(legend_ax)
            self.render_dashboard(dash_ax)
            self.render_mean_utility(qoe_ax)
            self.render_ues_connected(conn_ax)

        canvas = FigureCanvas(fig)
        canvas.draw()

        if mode == "rgb_array":
            # render RGB image for e.g. video recording
            # tostring_rgb() was removed in matplotlib >= 3.10; use buffer_rgba()
            # and drop the alpha channel instead
            data = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8)
            # reshape image from 1d array to 2d array, dropping alpha channel
            return data.reshape(canvas.get_width_height()[::-1] + (4,))[:, :, :3]

        elif mode == "human":
            # render RGBA image on pygame surface
            data = canvas.buffer_rgba()
            size = canvas.get_width_height()

            # set up pygame window to display matplotlib figure
            if self.window is None:
                pygame.init()
                self.clock = pygame.time.Clock()

                # set window size to figure's size in pixels
                window_size = size
                self.window = pygame.display.set_mode(window_size)

                # remove pygame icon from window; set icon to empty surface
                pygame.display.set_icon(Surface((0, 0)))

                # set window's caption and background color
                pygame.display.set_caption("MComEnv")

            # clear surface
            self.window.fill("white")

            # plot matplotlib's RGBA frame on the pygame surface
            screen = pygame.display.get_surface()
            plot = pygame.image.frombuffer(data, size, "RGBA")
            screen.blit(plot, (0, 0))

            # update the full display surface to the window
            pygame.display.flip()

            # cap the frame rate so consecutive frames are evenly paced,
            # otherwise rendering speed varies with how long each frame
            # takes to draw and playback looks choppy
            self.clock.tick(self.metadata["render_fps"])

            # handle pygame events (such as closing the window)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()

        else:
            raise ValueError("Invalid rendering mode.")

    def render_simulation(self, ax) -> None:
        colormap = colormaps["RdYlGn"]
        # define normalization for unscaled utilities
        unorm = plt.Normalize(self.utility.lower, self.utility.upper)

        for bs in self.stations.values():
            # plot BS ranges where UEs may connect or can receive a data rate of at least 1
            ax.fill(*self.mb_isolines[bs], color=RANGE_COLOR, alpha=0.07, linewidth=0, zorder=0)
            ax.plot(*self.mb_isolines[bs], color=RANGE_COLOR, alpha=0.6, linewidth=0.8, zorder=1)
            ax.plot(
                *self.conn_isolines[bs],
                color=RANGE_COLOR,
                alpha=0.4,
                linewidth=0.7,
                linestyle=(0, (4, 3)),
                zorder=1,
            )

        for bs in self.stations.values():
            for ue in self.connections[bs]:
                # color is connection's contribution to the UE's total utility
                share = self.datarates[(bs, ue)] / self.macro[ue]
                share = share * self.utility.unscale(self.utilities[ue])
                color = colormap(unorm(share))

                # add thin dark borders to lines for visibility
                ax.plot(
                    [ue.x, bs.x],
                    [ue.y, bs.y],
                    color=color,
                    path_effects=[
                        pe.Stroke(linewidth=2.8, foreground=TEXT_COLOR),
                        pe.Normal(),
                    ],
                    linewidth=1.8,
                    zorder=2,
                )

        for bs in self.stations.values():
            # plot BS symbol and annonate by its BS ID
            ax.plot(
                bs.x,
                bs.y,
                marker=BS_SYMBOL,
                markersize=21,
                markeredgewidth=0.1,
                color=TEXT_COLOR,
                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
                zorder=3,
            )
            bs_id = string.ascii_uppercase[bs.bs_id]
            ax.annotate(
                bs_id,
                xy=(bs.x, bs.y),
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

        for ue, utility in self.utilities.items():
            # plot UE by its (unscaled) utility
            color = colormap(unorm(self.utility.unscale(utility)))
            # use white labels on dark markers
            luminance = np.dot(color[:3], (0.299, 0.587, 0.114))

            # draw each marker together with its label, so overlapping UEs stay readable
            zorder = 4 + ue.ue_id / (self.NUM_USERS + 1)
            ax.scatter(
                ue.x, ue.y, s=120, color=color, edgecolors=TEXT_COLOR, linewidths=0.6, zorder=zorder
            )
            ax.annotate(
                ue.ue_id,
                xy=(ue.x, ue.y),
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

        ax.set_xlim([0, self.width])
        ax.set_ylim([0, self.height])
        ax.set_aspect("equal")

    def render_legend(self, ax) -> None:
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

    def scaled_utility_history(self) -> np.ndarray:
        """Mean (scaled) utility at each time step, limited to the utility's scaled bounds."""
        lower, upper = (
            self.utility.scale(self.utility.lower),
            self.utility.scale(self.utility.upper),
        )
        # without active UEs, the metric reports the unscaled lower bound
        return np.clip(self.monitor.scalar_results["mean utility"], lower, upper)

    def render_dashboard(self, ax) -> None:
        utilities = self.scaled_utility_history()
        datarates = self.monitor.scalar_results["mean datarate"]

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

    def render_history(self, ax, title: str, values, ylim: Tuple[float, float]) -> None:
        """Plot a metric's development over the episode."""
        time = np.arange(len(values))
        ax.plot(time, values, linewidth=1.5, color=RANGE_COLOR, clip_on=False)
        ax.plot(time[-1], values[-1], marker="o", markersize=4, color=RANGE_COLOR, clip_on=False)

        ax.set_title(title, loc="left", fontsize=8, color=MUTED_COLOR, pad=5)
        ax.set_xlim([0.0, self.EP_MAX_TIME])
        ax.set_ylim(ylim)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7, labelcolor=MUTED_COLOR, color=GRID_COLOR, length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID_COLOR)

    def render_mean_utility(self, ax) -> None:
        # the monitored utility is scaled, so scale the axis limits as well
        ylim = (self.utility.scale(self.utility.lower), self.utility.scale(self.utility.upper))
        self.render_history(ax, "Avg. utility", self.scaled_utility_history(), ylim)
        ax.tick_params(labelbottom=False)

    def render_ues_connected(self, ax) -> None:
        ues_connected = self.monitor.scalar_results["number connected"]
        self.render_history(ax, "Connected users", ues_connected, (0.0, len(self.users)))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_xlabel("Time step", fontsize=8, color=MUTED_COLOR)

    def close(self) -> None:
        """Closes the environment and terminates its visualization."""
        pygame.quit()
        self.window = None
        self.closed = True
