from abc import abstractmethod
from typing import Dict, Tuple

import numpy as np
from shapely.geometry import Point

from mobile_env.core.entities import BaseStation, UserEquipment

EPSILON = 1e-16


class _ExactPositionUE(UserEquipment):
    """UE whose position isn't truncated to integers, for smooth isolines."""

    @property
    def point(self):
        return Point(self.x, self.y)


class Channel:
    def __init__(self, **kwargs):
        pass

    def reset(self) -> None:
        pass

    @abstractmethod
    def power_loss(self, bs: BaseStation, ue: UserEquipment) -> float:
        """Calculate power loss for transmission between BS and UE."""
        pass

    def snr(self, bs: BaseStation, ue: UserEquipment):
        """Calculate SNR for transmission between BS and UE."""
        loss = self.power_loss(bs, ue)
        power = 10 ** ((bs.tx_power - loss) / 10)
        return power / ue.noise

    def isoline(
        self,
        bs: BaseStation,
        ue_config: Dict,
        map_bounds: Tuple,
        dthresh: float,
        num: int = 72,
    ):
        """Isoline where UEs receive at least `dthres` max. data (clipped to the map)."""
        width, height = map_bounds

        dummy = _ExactPositionUE(None, **ue_config)

        def exceeds(x, y):
            dummy.x, dummy.y = x, y
            return self.datarate(bs, dummy, self.snr(bs, dummy)) > dthresh

        # also cast rays towards the map's corners, so the outline doesn't cut them off
        corners = [(0.0, 0.0), (width, 0.0), (0.0, height), (width, height)]
        corner_angles = [np.arctan2(y - bs.y, x - bs.x) % (2 * np.pi) for x, y in corners]
        thetas = np.sort(np.append(np.linspace(EPSILON, 2 * np.pi, num=num), corner_angles))

        def outermost(theta):
            """Outermost point exceeding the threshold & whether it's on the map boundary."""
            x1, y1 = self.boundary_collison(theta, bs.x, bs.y, width, height)

            def position(frac):
                """Point on the line between BS (0) and collision with map (1)."""
                return bs.x + frac * (x1 - bs.x), bs.y + frac * (y1 - bs.y)

            # coarse search for the outermost sample where the data rate is exceeded
            fracs = np.linspace(0.0, 1.0, num=25)
            idx = max(i for i, frac in enumerate(fracs) if exceeds(*position(frac)))
            if idx + 1 == len(fracs):
                return position(1.0), True

            # refine by bisection
            inner, outer = fracs[idx], fracs[idx + 1]
            for _ in range(8):
                mid = (inner + outer) / 2
                if exceeds(*position(mid)):
                    inner = mid
                else:
                    outer = mid

            return position(inner), False

        isoline = []
        prev_theta, prev_clipped = None, None

        for theta in thetas:
            point, clipped = outermost(theta)

            # add the point where the isoline meets the map boundary between two rays
            if prev_theta is not None and clipped != prev_clipped:
                low, high = prev_theta, theta
                for _ in range(6):
                    mid = (low + high) / 2
                    crossing, mid_clipped = outermost(mid)
                    if mid_clipped == prev_clipped:
                        low = mid
                    else:
                        high = mid
                isoline.append(crossing)

            isoline.append(point)
            prev_theta, prev_clipped = theta, clipped

        xs, ys = zip(*isoline)
        return xs, ys

    @classmethod
    def datarate(cls, bs: BaseStation, ue: UserEquipment, snr: float):
        """Calculate max. data rate for transmission between BS and UE."""
        if snr > ue.snr_threshold:
            return bs.bw * np.log2(1 + snr)

        return 0.0

    @classmethod
    def boundary_collison(
        cls, theta: float, x0: float, y0: float, width: float, height: float
    ) -> Tuple:
        """Find point on map boundaries with angle theta to BS."""
        # collision with right boundary of map rectangle
        rgt_x1, rgt_y1 = width, np.tan(theta) * (width - x0) + y0
        # collision with upper boundary of map rectangle
        upr_x1, upr_y1 = (-1) * np.tan(theta - 1 / 2 * np.pi) * (height - y0) + x0, height
        # collision with left boundary of map rectangle
        lft_x1, lft_y1 = 0.0, np.tan(theta) * (0.0 - x0) + y0
        # collision with lower boundary of map rectangle
        lwr_x1, lwr_y1 = np.tan(theta - 1 / 2 * np.pi) * (y0 - 0.0) + x0, 0.0

        if theta == 0.0:
            return width, y0

        elif theta > 0.0 and theta < 1 / 2 * np.pi:
            x1 = np.min((rgt_x1, upr_x1, width))
            y1 = np.min((rgt_y1, upr_y1, height))
            return x1, y1

        elif theta == 1 / 2 * np.pi:
            return x0, height

        elif theta > 1 / 2 * np.pi and theta < np.pi:
            x1 = np.max((lft_x1, upr_x1, 0.0))
            y1 = np.min((lft_y1, upr_y1, height))
            return x1, y1

        elif theta == np.pi:
            return 0.0, y0

        elif theta > np.pi and theta < 3 / 2 * np.pi:
            return np.max((lft_x1, lwr_x1, 0.0)), np.max((lft_y1, lwr_y1, 0.0))

        elif theta == 3 / 2 * np.pi:
            return x0, 0.0

        else:
            x1 = np.min((rgt_x1, lwr_x1, width))
            y1 = np.max((rgt_y1, lwr_y1, 0.0))
            return x1, y1


class OkumuraHata(Channel):
    def power_loss(self, bs: BaseStation, ue: UserEquipment):
        distance = bs.point.distance(ue.point)

        ch = 0.8 + (1.1 * np.log10(bs.frequency) - 0.7) * ue.height - 1.56 * np.log10(bs.frequency)
        tmp_1 = 69.55 - ch + 26.16 * np.log10(bs.frequency) - 13.82 * np.log10(bs.height)
        tmp_2 = 44.9 - 6.55 * np.log10(bs.height)

        # add small epsilon to avoid log(0) if distance = 0
        return tmp_1 + tmp_2 * np.log10(distance + EPSILON)
