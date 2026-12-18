"""Value-based heuristic bidding strategy for shared charging auctions.

Every vehicle below the recharge threshold bids for one slot at its nearest
feasible station that it has not lost at yet. A fleet's won slots go to its
highest bidders at that station (assign), who are dispatched right away and do
not bid again before their slot ends. After MAX_LOST_BIDS lost rounds, after one lost
bid at the p_out cap (bid + p * E >= OUTSIDE_CAP_SHARE * p_out * E), or if no
untried station is feasible, the vehicle charges outside the auction at p_out at
its nearest station in the next round. A vehicle that cannot reach any station, without its energy
reserve, is stranded: it is not dispatched and stays in STANDBY.

Level 0  B         = b_econ + u^gamma * S_out                      bid per slot
         WTP_tot   = B + p(h_ch) * E  <=  p_out * E
Level 1  b_econ    = min(alpha * WTP_econ^+, (p_out - p(h_ch))^+ * E)
         b_econ+el = p(h_ch) * E + b_econ
         S_out     = (p_out * E - b_econ+el)^+
         u         = clip(1 - (e_v - e_safe) / (e_thr - e_safe), 0, 1)
         e_thr     = RECHARGE_THRESHOLD(h) * capacity               SoC below which vehicles bid
Level 2  WTP_econ  = V - OC + dP
         n~        = (e_v - e_safe)^+ / e_trip,   n = floor(n~)
Level 3  V         = r_post * tau_block
         OC        = r_pre * min(tau_block, n * tau_trip)
         dP        = (p(h_ch + 1) - p(h_ch)) * E
         e_trip    = consumption * (D_mean + D_pick_mean) / 1000
Level 4  r_pre     = r_f(z_v, h(t_free)),   r_post = r_f(z_s, h(t_end))
         tau_trip  = (D_mean + D_pick_mean) / velocity
Level 5  r_f(z,h)  = G_f(z,h) / (N_f(z,h) * 60)                    per day type
Level 6  G_f(z,h)  = sum_j (P_j - c_v * (D_pick_j + D_j) / 1000)   fulfilled trips from z in h
         N_f(z,h)  = mean fleet vehicles in z, sampled at every auction in h

"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from simulation.helper.time import SimulationTimeConverter
from simulation.operator.operator_log import OperatorLogEntryListener
from simulation.operator.operator_log.operator_log_entry import FulfilledOperatorLogEntry
from simulation.operator.ride_hailing_fleet import RideHailingFleet

if TYPE_CHECKING:
    from collections.abc import Callable

    from simulation.context.simulation_context import SimulationContext
    from simulation.helper.configuration.configuration import (
        RideHailingSharedChargingOperationsConfig,
    )
    from simulation.helper.types import RegionId
    from simulation.operator.interface.operator_interface import OperatorInterface
    from simulation.operator.operator_log import OperatorLogEntry
    from simulation.vehicle.ride_hailing_vehicle import RideHailingVehicle

MINUTES_PER_HOUR = 60
HOURS_PER_DAY = 24
MAX_LOST_BIDS = 3  # lost rounds before a vehicle charges outside the auction at p_out
OUTSIDE_CAP_SHARE = 1.01  # a lost bid this close to p_out * E sends the vehicle outside right away

Bids = dict["RegionId", list[tuple[int, float, int]]]


def _cell(time: float) -> tuple[int, int, int]:
    """(weekend, hour of day, day index) of a simulation time."""
    return (
        int(SimulationTimeConverter.convert_to_day_of_week_bucket(time)),
        SimulationTimeConverter.hour_of_day(time),
        SimulationTimeConverter.days(time),
    )


def to_auction_bids(evaluations: list[dict], participant_id: int) -> Bids | None:
    """Turn per-vehicle evaluations into the auction format {station: [(1, price, id), ...]}."""
    bids: Bids = {}
    for ev in evaluations:
        if ev["bid"] > 0:
            bids.setdefault(ev["cs"], []).append((1, round(float(ev["bid"]), 4), participant_id))
    return bids or None


class ValueBasedBiddingStrategy(OperatorLogEntryListener):
    """Heuristic bidder valuing charging slots by the fleet's realised profit rate.

    Parameters
    ----------
    sim : SimulationContext
        Simulation context (clock).
    operator : OperatorInterface
        Bidding operator, must own a RideHailingFleet.
    ops_config : RideHailingSharedChargingOperationsConfig
        Operations config with the heuristic parameters.
    distance_matrix : pd.DataFrame
        Hex-to-hex distances in meters (rows = station, columns = vehicle hex).
    price : Callable[[float], float]
        Energy price p(t) in EUR/kWh at simulation time t.
    timeslot_duration : int
        Length of one auctioned slot in minutes.
    """

    __slots__ = (
        "_bid_log",
        "_capped",
        "_cfg",
        "_days",
        "_distance_matrix",
        "_fleet",
        "_last_evaluations",
        "_locked",
        "_lost_at",
        "_outside",
        "last_demand",
        "_n_samples",
        "_presence",
        "_price",
        "_profit",
        "_sim",
        "_timeslot_duration",
        "_trip_sum",
        "_vehicles",
        "_first_bids",
        "_rates_done",
    )

    def __init__(
        self,
        sim: SimulationContext,
        operator: OperatorInterface,
        ops_config: RideHailingSharedChargingOperationsConfig,
        distance_matrix: pd.DataFrame,
        price: Callable[[float], float],
        timeslot_duration: int,
    ) -> None:
        fleet = operator.fleet
        if not isinstance(fleet, RideHailingFleet):
            raise TypeError("Fleet must be of type RideHailingFleet")

        self._sim = sim
        self._fleet = fleet
        self._cfg = ops_config
        self._distance_matrix = distance_matrix
        self._price = price
        self._timeslot_duration = timeslot_duration
        self._bid_log: list[dict] = []
        self._vehicles: dict = {}
        self.last_demand: dict[str, int] = {"candidates": 0, "blocked": 0, "stranded": 0}

        # Coupling of bids and dispatch
        self._lost_at: dict = defaultdict(set)  # vehicle uid -> stations lost at since the last win
        self._locked: dict = {}  # vehicle uid -> end of its won slot / outside charging
        self._last_evaluations: list[dict] = []  # bids of the open round
        self._outside: list[tuple] = []  # (vehicle, station, reachable) to charge outside the auction
        self._capped: set = set()  # vehicle uids that lost a bid at the p_out cap

        # Statistics of the fleet's own operation (key: weekend, hour[, hex])
        self._profit: dict[tuple[int, int, RegionId], float] = defaultdict(float)  # G_f
        self._presence: dict[tuple[int, int, RegionId], int] = defaultdict(int)  # sum of N_f
        self._n_samples: dict[tuple[int, int], int] = defaultdict(int)  # |T_h|
        self._days: dict[tuple[int, int], set[int]] = defaultdict(set)  # observed days
        self._trip_sum = np.zeros(3)  # count, sum D_j, sum D_pick_j

        # MA-LS: remember the first bids of each vehicle at each station for learnable margins
        self._first_bids: dict = defaultdict(int)  # (weekend, hour, station) -> first bids, for d_s
        self._rates_done = False

        operator.operator_log.add_listener(self)

    # ------------------------------------------------------------------ #
    # Data collection: fulfilled trips (G_f, D_mean, D_pick) and presence (N_f)
    # ------------------------------------------------------------------ #

    def _learning(self) -> bool:
        now = self._sim.env.now
        end = self._cfg.RATE_LEARNING_END
        return now >= self._cfg.RATE_LEARNING_START and (end is None or now <= end)

    def _vehicle(self, uid: object) -> RideHailingVehicle | None:
        if uid not in self._vehicles:  # vehicles may register after the strategy
            self._vehicles = {v.uid: v for v in self._fleet.vehicles}
        return self._vehicles.get(uid)

    def on_transaction(self, transaction: OperatorLogEntry) -> None:
        """Book a fulfilled trip of this fleet into G_f(z, h) and the trip means."""
        if not isinstance(transaction, FulfilledOperatorLogEntry) or not self._learning():
            return
        vehicle = self._vehicle(transaction.vehicle_uid)
        if vehicle is None:
            return
        d_pick = transaction.est_pickup_wait * vehicle.velocity
        cost = vehicle.cost_config.PER_KM * (d_pick + transaction.distance) / 1000
        we, h, _ = _cell(transaction.time_start)
        self._profit[we, h, transaction.origin] += transaction.price - cost
        self._trip_sum += (1.0, transaction.distance, d_pick)

    def _sample_presence(self) -> None:
        """N_f(z, tau): fleet vehicles per hex at this auction, regardless of state."""
        if not self._learning():
            return
        we, h, day = _cell(self._sim.env.now)
        self._n_samples[we, h] += 1
        self._days[we, h].add(day)
        for vehicle in self._fleet.vehicles:
            self._presence[we, h, vehicle.position.get_region_id()] += 1

    # ------------------------------------------------------------------ #
    # Profit rate and trip means
    # ------------------------------------------------------------------ #

    def profit_rate(self, zone: RegionId, time: float) -> float:
        """r_f(z, h) = G_f(z, h) / (N_f(z, h) * 60) in EUR per vehicle-minute.

        Falls back to the city-wide rate of the hour if z was never occupied in h,
        and to 0 if the hour was never observed.
        """
        we, h, _ = _cell(time)
        n = self._n_samples.get((we, h), 0)
        if n == 0:
            return 0.0
        days = len(self._days[we, h])
        presence = self._presence.get((we, h, zone), 0)
        if presence > 0:
            profit, vehicles = self._profit.get((we, h, zone), 0.0), presence / n
        else:
            profit = sum(v for (w, hh, _), v in self._profit.items() if (w, hh) == (we, h))
            vehicles = sum(v for (w, hh, _), v in self._presence.items() if (w, hh) == (we, h)) / n
        return profit / days / max(vehicles, 1e-9) / MINUTES_PER_HOUR

    def _trip(self, vehicle: RideHailingVehicle) -> tuple[float, float]:
        """tau_trip [min] and e_trip [kWh] from the means over fulfilled trips."""
        count, d_sum, pick_sum = self._trip_sum
        distance = (d_sum + pick_sum) / count if count else self._cfg.FALLBACK_TRIP_DISTANCE_M
        return distance / vehicle.velocity, vehicle.energy_system.calculate_energy_required(distance)

    @staticmethod
    def _can_reach(vehicle: RideHailingVehicle, distance: float) -> bool:  # MA-LS
        """Energy covers the straight-line distance to a station after the current trip; the reserve is not required (buffer for detours)."""
        return vehicle.energy_system.has_enough_energy(distance=distance, use_buffer=False)

    def _status(self, vehicle: RideHailingVehicle, all_stations: list[RegionId]) -> tuple[bool, bool]:
        """(blocked, stranded): no trip left above the reserve / no station reachable."""
        es = vehicle.energy_system
        try:
            d_min = float(self._distance_matrix[vehicle.destination.get_region_id()].loc[all_stations].min())
        except KeyError:
            return False, False
        _, e_trip = self._trip(vehicle)
        e_safe = es.calculate_energy_required(d_min) + es.reserve_energy
        stranded = not self._can_reach(vehicle, d_min)
        return es.predicted_energy - e_safe < e_trip, stranded

    # ------------------------------------------------------------------ #
    # Valuation of one vehicle
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        vehicle: RideHailingVehicle,
        stations: dict[RegionId, float],
        all_stations: list[RegionId],
        timeslot_start: float,
        skip: set | frozenset = frozenset(),
        soc_ref: float = 0.2,
    ) -> dict | None:
        """Bid of one vehicle at its nearest feasible station outside `skip`; None if none is feasible.

        `soc_ref` is the recharge threshold (SoC) at which urgency u starts to rise from 0.
        """
        cfg = self._cfg
        now = self._sim.env.now
        es = vehicle.energy_system
        z_v = vehicle.destination.get_region_id()
        e_v = es.predicted_energy
        t_free = max(now, vehicle.estimated_completion_time)
        slot_end = timeslot_start + self._timeslot_duration

        try:
            dist = self._distance_matrix[z_v]  # distances from all hexes to z_v
            d_min = float(dist.loc[all_stations].min())
        except KeyError:
            return None

        # Level 1: nearest feasible station s*
        best = None
        for loc in sorted((s for s in stations if s not in skip), key=lambda s: dist[s]):
            d_vs = float(dist[loc])
            if not self._can_reach(vehicle, d_vs):
                continue
            t_ch = max(t_free + d_vs / vehicle.velocity, timeslot_start)
            tau_use = slot_end - t_ch
            if tau_use < cfg.MIN_CHARGE_MINUTES:
                continue
            power = stations[loc]
            energy = min(power * tau_use / MINUTES_PER_HOUR, es.capacity - e_v + es.calculate_energy_required(d_vs))
            if energy > 0:
                best = (loc, power, d_vs, t_ch, energy)
                break
        if best is None:
            return None
        z_s, power, d_vs, t_ch, energy = best

        # Level 2/3: remaining range and time window
        tau_trip, e_trip = self._trip(vehicle)
        e_safe = es.calculate_energy_required(d_min) + es.reserve_energy
        n_cont = max(0.0, e_v - e_safe) / max(e_trip, 1e-9)
        n_v = int(n_cont)
        t_end = t_ch + energy / power * MINUTES_PER_HOUR
        tau_block = t_end - t_free

        # Level 2/3: economic willingness to pay
        r_pre = self.profit_rate(z_v, t_free)
        r_post = self.profit_rate(z_s, t_end)
        value = r_post * tau_block
        opportunity_cost = r_pre * min(tau_block, n_v * tau_trip)
        p_ch = self._price(timeslot_start)
        delta_p = (self._price(t_ch + MINUTES_PER_HOUR) - p_ch) * energy
        wtp_econ = value - opportunity_cost + delta_p

        # Level 1: economic bid, price saving, urgency
        p_out = cfg.OUTSIDE_PRICE_PER_KWH
        b_econ = min(cfg.BID_SHADING * max(wtp_econ, 0.0), max(p_out - p_ch, 0.0) * energy)
        b_econ_elec = p_ch * energy + b_econ
        s_out = max(p_out * energy - b_econ_elec, 0.0)
        #u = float(np.clip(1.0 - n_cont / cfg.CRITICAL_TRIPS, 0.0, 1.0))
        e_thr = soc_ref * es.capacity #old
        u = 1.0 if e_thr <= e_safe else float(np.clip(1.0 - (e_v - e_safe) / (e_thr - e_safe), 0.0, 1.0))

        # Level 0: bid
        bid = b_econ + u**cfg.URGENCY_EXPONENT * s_out

        return {
            "time": now,
            "timeslot": timeslot_start,
            "vehicle_id": vehicle.uid,
            "z_v": z_v,
            "cs": z_s,
            "soc": e_v / es.capacity,
            "distance_m": d_vs,
            "energy_kwh": energy,
            "tau_block": tau_block,
            "n_cont": n_cont,
            "n_v": n_v,
            "r_pre": r_pre,
            "r_post": r_post,
            "value": value,
            "opportunity_cost": opportunity_cost,
            "p_ch": p_ch,
            "delta_p": delta_p,
            "wtp_econ": wtp_econ,
            "b_econ": b_econ,
            "b_econ_elec": b_econ_elec,
            "s_out": s_out,
            "u": u,
            "bid": bid,
            "wtp_tot": bid + p_ch * energy,
        }

    # ------------------------------------------------------------------ #
    # Bidding
    # ------------------------------------------------------------------ #

    def evaluate_fleet(
        self,
        auctioned_timeslot: float,
        auctioned_capacity: dict[RegionId, int],
        state_of_charge_threshold: list[float] | float,
        station_power: dict[RegionId, float],
    ) -> list[dict]:
        """Evaluations of all vehicles below the threshold (one dict per bidding vehicle)."""
        self._sample_presence()
        threshold = state_of_charge_threshold
        if not isinstance(threshold, list):
            threshold = [threshold] * HOURS_PER_DAY
        now = self._sim.env.now
        self._locked = {uid: end for uid, end in self._locked.items() if end > now}
        vehicles = [  # unreserved, below the threshold, not holding a slot
            v for v in self._fleet.mark_vehicles_to_be_charged(threshold) if v.uid not in self._locked
        ]
        candidates = {v.uid for v in vehicles}
        for uid in [u for u in self._lost_at if u not in candidates]:  # charged or back above threshold
            del self._lost_at[uid]
        self._capped &= candidates

        all_stations = list(auctioned_capacity)
        soc_ref = threshold[_cell(float(auctioned_timeslot))[1]]  # urgency reference = recharge threshold
        status = [self._status(v, all_stations) for v in vehicles]
        self.last_demand = {
            "candidates": len(vehicles),
            "blocked": int(sum(b for b, _ in status)),
            "stranded": int(sum(s for _, s in status)),
        }
        stations = {loc: station_power[loc] for loc, cap in auctioned_capacity.items() if cap > 0}
        self._last_evaluations = []
        for vehicle, (blocked, stranded) in zip(vehicles, status, strict=True):
            if stranded:  # no station reachable: stays in STANDBY, is not dispatched 
               continue
            lost = self._lost_at.get(vehicle.uid, set())
            if len(lost) >= MAX_LOST_BIDS or vehicle.uid in self._capped or (blocked and lost):
                self._plan_outside(vehicle, all_stations)
                continue
            ev = self.evaluate(vehicle, stations, all_stations, float(auctioned_timeslot), skip=lost, soc_ref=soc_ref) if stations else None
            if ev is None and lost:  # no untried feasible station left
                self._plan_outside(vehicle, all_stations)
                continue
            if ev is not None:
                ev["vehicle"] = vehicle
                ev["lost_before"] = len(lost)
                self._last_evaluations.append(ev)
        
        if self._learning():  # MA-LS: demand per hub = bids at the first-choice station
            we, h, _ = _cell(now)
            for ev in self._last_evaluations:
                if ev["lost_before"] == 0:
                    self._first_bids[we, h, ev["cs"]] += 1
        self._bid_log.extend({k: v for k, v in ev.items() if k != "vehicle"} for ev in self._last_evaluations)
        return self._last_evaluations

    # ------------------------------------------------------------------ #
    # Coupling: winners, losers, outside charging
    # ------------------------------------------------------------------ #

    def _plan_outside(self, vehicle: RideHailingVehicle, all_stations: list[RegionId], reachable: bool = True) -> None:
        """Queue a vehicle to charge outside the auction at its nearest station (reachable: not stranded)."""
        try:
            dist = self._distance_matrix[vehicle.destination.get_region_id()].loc[all_stations]
        except KeyError:
            return
        self._outside.append((vehicle, dist.idxmin(), reachable))
        self._lost_at.pop(vehicle.uid, None)
        self._capped.discard(vehicle.uid)
        self._locked[vehicle.uid] = self._sim.env.now + self._timeslot_duration

    def take_outside(self) -> list[tuple]:
        """Vehicles to charge outside the auction now: [(vehicle, nearest station, reachable)]."""
        out, self._outside = self._outside, []
        return out

    def assign(self, result: dict, timeslot_start: float) -> list[tuple]:
        """Give each won slot to the fleet's highest bidder at that station.

        Parameters
        ----------
        result : dict
            Own allocation per station {station: (won capacity, clearing price)}.
        timeslot_start : float
            Start of the auctioned slot.

        Returns
        -------
        list of (RideHailingVehicle, RegionId)
            Winning vehicles and their stations. Bidders that did not win remember the station;
            those that lost at the p_out cap go outside in the next round.
        """
        by_station: dict = defaultdict(list)
        for ev in self._last_evaluations:
            if ev["bid"] > 0:
                by_station[ev["cs"]].append(ev)
        winners = []
        cap = OUTSIDE_CAP_SHARE * self._cfg.OUTSIDE_PRICE_PER_KWH
        slot_end = timeslot_start + self._timeslot_duration
        for station, evs in by_station.items():
            won = int((result or {}).get(station, (0, 0.0))[0])
            evs.sort(key=lambda e: e["bid"], reverse=True)
            for i, ev in enumerate(evs):
                uid = ev["vehicle_id"]
                if i < won:
                    winners.append((ev["vehicle"], station))
                    self._lost_at.pop(uid, None)
                    self._locked[uid] = slot_end
                else:
                    self._lost_at[uid].add(station)
                    if ev["wtp_tot"] >= cap * ev["energy_kwh"]:
                        self._capped.add(uid)
        self._last_evaluations = []
        return winners

    def rate_table(self) -> list[dict]:  # MA-LS
        """Learned r_f per (weekend, hour, zone) in EUR per vehicle-hour, for the report map."""
        rows = []
        for (we, h, z), presence in self._presence.items():
            n, days = self._n_samples.get((we, h), 0), len(self._days.get((we, h), ()))
            if n and days and presence:
                rows.append({"we": we, "h": h, "zone": z, "rate": self._profit.get((we, h, z), 0.0) / days / (presence / n)})
        return rows

    def take_rate_table(self) -> list[dict]:  # MA-LS
        """The rate table once, at the first call after RATE_LEARNING_END; else []."""
        end = getattr(self._cfg, "RATE_LEARNING_END", None)
        if self._rates_done or end is None or self._sim.env.now < end - 2 * self._timeslot_duration: # MA-LS: allow for one more round after the end of learning
            return []
        self._rates_done = True
        return self.rate_table()

    def first_bid_rate(self, station, time: float) -> float:  # MA-LS
        """d_s: mean first-choice bids per auction at this station and hour (this fleet)."""
        we, h, _ = _cell(time)
        n = self._n_samples.get((we, h), 0)
        return self._first_bids.get((we, h, station), 0) / n if n else 0.0

    @property
    def bid_log(self) -> pd.DataFrame:
        """All evaluated bids incl. their components, for plausibility checks."""
        return pd.DataFrame(self._bid_log)

   
