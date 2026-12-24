"""Describe an env's state as plain data, which all visualizations are drawn from."""

import string
from typing import Dict

import numpy as np


def station_label(bs_id: int) -> str:
    """Letter for the first 26 BSs, the BS ID thereafter."""
    letters = string.ascii_uppercase
    return letters[bs_id] if 0 <= bs_id < len(letters) else str(bs_id)


def scene(env) -> Dict:
    """Everything that doesn't change during an episode: map, BSs, and their ranges."""

    def outline(isoline):
        return [[round(float(x), 2), round(float(y), 2)] for x, y in zip(*isoline)]

    # isolines only depend on the BSs and channel, so compute them just once per env
    if env.conn_isolines is None:
        env.conn_isolines = env.bs_isolines(0.0)
    if env.mb_isolines is None:
        env.mb_isolines = env.bs_isolines(1.0)

    lower, upper = env.utility.scale(env.utility.lower), env.utility.scale(env.utility.upper)
    return {
        "width": float(env.width),
        "height": float(env.height),
        "max_time": int(env.EP_MAX_TIME),
        "num_users": env.NUM_USERS,
        "utility_bounds": [float(lower), float(upper)],
        "stations": [
            {
                "id": bs.bs_id,
                "label": station_label(bs.bs_id),
                "x": float(bs.x),
                "y": float(bs.y),
                # where UEs can receive a data rate of at least 1 or connect at all
                "rate_range": outline(env.mb_isolines[bs]),
                "connection_range": outline(env.conn_isolines[bs]),
            }
            for bs in env.stations.values()
        ],
    }


def snapshot(env) -> Dict:
    """The env's state after its latest time step."""
    lower, upper = env.utility.lower, env.utility.upper

    def quality(utility) -> float:
        """Position of an unscaled utility between the worst (0) and best (1) one."""
        return round(float(np.clip((utility - lower) / (upper - lower), 0.0, 1.0)), 3)

    links = []
    for bs in env.stations.values():
        for ue in sorted(env.connections[bs], key=lambda ue: ue.ue_id):
            datarate, total = env.datarates[(bs, ue)], env.macro[ue]
            # quality is the connection's contribution to the UE's total utility
            share = datarate / total if total > 0 else 0.0
            links.append(
                {
                    "station": bs.bs_id,
                    "user": ue.ue_id,
                    "datarate": float(datarate),
                    "quality": quality(share * env.utility.unscale(env.utilities[ue])),
                }
            )

    scalars = env.monitor.scalar_results
    # utilities are computed before UEs arrive and depart at the end of a time step, so go by the
    # active UEs; those that just arrived don't have a data rate yet
    utilities = {ue: env.utilities.get(ue, env.utility.scale(lower)) for ue in env.active}
    return {
        "time": int(env.time),
        "users": [
            {
                "id": ue.ue_id,
                "x": round(float(ue.x), 2),
                "y": round(float(ue.y), 2),
                "utility": round(float(utility), 3),
                "quality": quality(env.utility.unscale(utility)),
            }
            for ue, utility in utilities.items()
        ],
        "links": links,
        "mean_utility": float(scalars["mean utility"][-1]),
        "mean_datarate": float(scalars["mean datarate"][-1]),
        "connected": int(scalars["number connected"][-1]),
    }
