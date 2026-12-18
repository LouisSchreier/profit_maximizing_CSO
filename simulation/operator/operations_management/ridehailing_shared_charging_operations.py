from __future__ import annotations  # noqa: D100

import dataclasses
from collections import namedtuple
from typing import TYPE_CHECKING

from market_viz.recorder import record, set_setting  # MA-LS
from simulation.operator.operations_management.algorithms.demand_reduction import (
    apply_demand_reduction,
    reduce_evaluations,
)
from simulation.operator.operations_management.algorithms.value_based_bidding_strategy import (
    ValueBasedBiddingStrategy,
    to_auction_bids,
)

from simulation.operator.data_transfer_object import ChargingSession  # MA-LS
from simulation.tasks.base.vehicle_session import VehicleSession  # MA-LS
from simulation.tasks.operations.autonomous_relocation_task import SafeRelocationTask  # MA-LS
from simulation.tasks.operations.outside_charging_task import OutsideChargingTask  # MA-LS

MINUTES_PER_HOUR = 60 # MA-LS

from simulation.infrastructure.charging_stations.virtual_charging_infrastructure import (
    VirtualChargingInfrastructure,
)
from simulation.operator.operations_management.algorithms.distance_based_bidding_strategy import (
    get_bid,
)
from simulation.operator.operations_management.ride_hailing_operations import (
    RideHailingOperations,
)
from simulation.operator.operations_management.ridehailing_greedy_charging_operations import (
    RideHailingGreedyChargingOperations,
)
from simulation.world.markets.interfaces.bidder_interface import BidderInterface

if TYPE_CHECKING:
    import pandas as pd

    from simulation.operator.operations_management.operations import (
        OperationsDependencies,
    )


class RideHailingSharedChargingOperations(RideHailingOperations, BidderInterface):  # noqa: D101
    __slots__ = (
        "_auction",
        "_bidding_parameters",
        "_charging_operations",
        "_config",
        "_deps",
        "_distance_matrix",
        "_operations_config",
        "_sim",
        "_state_of_charge_threshold",
        "_virtual_charging_infrastructure",
        "_world",
        "_bidding_strategy",
    )

    def __init__(self, deps: OperationsDependencies) -> None:
        super().__init__(deps)

        self._deps = deps

        self._auction = self._operator.charging_infrastructure.auction

        BidderInterface.__init__(self, env=self._env, auction=self._auction)

        self._virtual_charging_infrastructure: VirtualChargingInfrastructure | None = (
            None
        )
        # self._bidding_strategy = bidding_strategy
        self._state_of_charge_threshold = self._config.RECHARGE_THRESHOLD
        self._charging_operations = None

        self._bidding_strategy: ValueBasedBiddingStrategy | None = None  # MA-LS

    def execute(self):  # noqa: ANN201, D102
        # defer some of the initialization to after the operator has registered everything
        self._virtual_charging_infrastructure = VirtualChargingInfrastructure(
            sim=self._sim,
            charging_infrastructure=self._operator.charging_infrastructure,
            lookahead=self._auction._shared_charging_config.AUCTION_LOOKAHEAD,  # noqa: SLF001
        )

        # hack a virtual operator reference into it?
        VirtualOperator = namedtuple(
            "VirtualOperator", ["fleet", "charging_infrastructure"]
        )

        virtual_operator = VirtualOperator(
            fleet=self._operator.fleet,
            charging_infrastructure=self._virtual_charging_infrastructure,
        )

        patched_deps = dataclasses.replace(
            self._deps, operator=virtual_operator
        )  # shallow copy, as we want to retain references to sim and world

        self._charging_operations = RideHailingGreedyChargingOperations(patched_deps)
        
        if self._config.BIDDING_STRATEGY == "value":  # MA-LS
            self._bidding_strategy = ValueBasedBiddingStrategy(
                sim=self._sim,
                operator=self._operator,
                ops_config=self._config,
                distance_matrix=self._distance_matrix,
                price=self._operator.charging_infrastructure._price_at,
                timeslot_duration=self._auction._shared_charging_config.TIMESLOT_DURATION,  # noqa: SLF001
            )
        # Set settings for market_viz in recorder.py
        set_setting("P_OUT", self._config.OUTSIDE_PRICE_PER_KWH)  # MA-LS: single source for the report
        set_setting("LATE_MINUTES", self._config.LATE_MINUTES)  # MA-LS: single automatic source for the report
        set_setting("BOUNDARY_GEOJSON", self._sim.config.path.bounding_box)  # MA-LS: from the dataset

        self._env.process(self._delay_charging_operations())

        while True:
            # this operator has two jobs to do:
            # 1) bid for capacity
            # 2) charge vehicles - done by self._charging_operations

            yield self._env.process(self._bid_for_capacity())

    def _bid_for_capacity(self):  # noqa: ANN202
        yield self._auction.open_for_bidding
        # timeslots are denoted by their start time and have length `self._config.shared_charging_auction.TIMESLOT_DURATION`
        auctioned_timeslot = self._auction.next_timeslot
        auctioned_capacity = self._auction.get_auctioned_capacity()
        self.logger.debug("Auction opened for timeslot %s", auctioned_timeslot)

        # TODO: refactor to be a method of somethign like "BiddingStrategy"
        # TODO: right now we track bids through the auction, maybe we can use transactions for that?
        

        if self._bidding_strategy is not None:  # MA-LS
            self._bids = self._value_bids(auctioned_timeslot, auctioned_capacity)
        else:
            self._bids = get_bid(
                auctioned_timeslot=auctioned_timeslot,
                auctioned_capacity=auctioned_capacity,
                bid_decay=self._config.BID_DECAY,
                random_overbidding=self._config.RANDOM_OVERBIDDING,
                overbid_prob=self._config.OVERBID_PROB,
                bid_default=self._config.BID_DEFAULT,
                operator_reference=self._operator,
                state_of_charge_threshold=self._state_of_charge_threshold,
                participant_id=self._auction_participant_id,
                distance_matrix=self._distance_matrix,
            )
            if self._config.DEMAND_REDUCTION:
                self._bids = apply_demand_reduction(self._bids, self._config.N_FLEETS)

        if self._bids:
            self._auction.place_bid(self._bids)

        self.bidding_done.succeed()
        self.bidding_done = self._env.event()
        self.logger.debug("Bids placed for timeslot %s", auctioned_timeslot)

        self._result = yield self.result_announced
        self.result_announced = self._env.event()
        self.logger.debug("Results received for timeslot %s", auctioned_timeslot)

        self._virtual_charging_infrastructure.update(
            availability={k: v[0] for k, v in self._result.items()},
            timeslot=auctioned_timeslot,
        )

        if self._bidding_strategy is not None:  # MA-LS
            self._dispatch_winners(auctioned_timeslot)
            if self._config.OUTSIDE_CHARGING:
                self._dispatch_outside() # MA-LS

    def _value_bids(self, timeslot: float, capacity: dict) -> dict | None:  # MA-LS
        """Value heuristic per vehicle, optional demand reduction, auction format."""
        infra = self._operator.charging_infrastructure
        power = {loc: infra.get_charging_station_by_location(loc).power for loc in capacity}
        evaluations = self._bidding_strategy.evaluate_fleet(
            timeslot, capacity, self._state_of_charge_threshold, power
        )
        for row in self._bidding_strategy.take_rate_table():  # MA-LS: learned r_f once, after the warm-up
            record("rates", fleet=self._auction_participant_id, **row)
        if self._config.DEMAND_REDUCTION:
            reduce_evaluations(evaluations, self._config.N_FLEETS)
        pid = self._auction_participant_id
        record("demand", fleet=pid, **self._bidding_strategy.last_demand)  # MA-LS
        for ev in evaluations:
            record("bid_detail", fleet=pid, u=ev["u"], bid=ev["bid"], reduced=ev.get("reduced", False),
                   slot=timeslot, cs=ev["cs"], bid_raw=ev.get("bid_raw", ev["bid"]),
                   energy=ev["energy_kwh"], p=ev["p_ch"],
                   r_pre=ev["r_pre"], r_post=ev["r_post"], dP=ev["delta_p"],
                   oc=ev["opportunity_cost"], tau=ev["tau_block"])  # MA-LS
        return to_auction_bids(evaluations, pid)

    def _dispatch_winners(self, timeslot: float) -> None:  # MA-LS
        """Send each winning vehicle right away to the station it won at."""
        vci = self._virtual_charging_infrastructure
        for vehicle, location in self._bidding_strategy.assign(self._result, timeslot):
            station = vci.get_charging_station_by_location(location)
            if station.capacity <= 0:
                continue
            session = ChargingSession.create(
                sim=self._sim, vehicle=vehicle, charging_station=station, scheduled_time=timeslot
            )
            self._env.process(self._charging_operations._track_session(session))  # noqa: SLF001
            self._env.process(self._execute_autonomous_charging_session(session))
            # the slot is taken: greedy must not hand it out again
            station.update_capacity(station.capacity - 1, station.valid_timeframe)

    def _dispatch_outside(self) -> None:  # MA-LS
        """Charge vehicles outside the auction at p_out, for one slot length minus the drive."""
        infra = self._operator.charging_infrastructure
        slot_duration = self._auction._shared_charging_config.TIMESLOT_DURATION  # noqa: SLF001
        for vehicle, location, reachable in self._bidding_strategy.take_outside():
            es = vehicle.energy_system
            station = infra.get_charging_station_by_location(location)
            tasks: list = []
            distance = 0.0
            if reachable:  # drive to the public charger at the nearest station
                distance = vehicle.destination << station.centre
                tasks.append(SafeRelocationTask(
                    sim=self._sim, vehicle=vehicle, destination=station.centre, distance=distance))
            else:  # stranded: charges where it stands
                location = vehicle.destination.get_region_id()
            duration = max(slot_duration - distance / vehicle.velocity, 1.0)
            arrival_energy = es.predicted_energy - es.calculate_energy_required(distance)
            kwh = min(station.power * duration / MINUTES_PER_HOUR, es.capacity - arrival_energy)
            if kwh <= 0:
                continue
            tasks.append(OutsideChargingTask(
                sim=self._sim, vehicle=vehicle, duration=duration, kwh=kwh,
                price_per_kWh=self._config.OUTSIDE_PRICE_PER_KWH,
                location=location, fleet=self._auction_participant_id))
            session = VehicleSession(
                sim=self._sim, vehicle=vehicle, reservation=vehicle.reserve(), tasks=tasks, holder=None)
            self._env.process(session.execute())


    @property
    def bid_log(self) -> pd.DataFrame | None:
        """All evaluated bids with their components (value strategy only)."""
        return None if self._bidding_strategy is None else self._bidding_strategy.bid_log

    def _delay_charging_operations(self):  # noqa: ANN202
        # Logic: Wait until t=1 because we start auctions at t=0+(auction_interval) and then the charging operations process can run in intervals of auction_interval, this works because the auction is instant from simulation-time perspective

        yield self._env.timeout(1)
        self._env.process(self._charging_operations.execute())

    @property
    def job_transactions(self) -> pd.DataFrame:  # noqa: D102
        return self._charging_operations.job_transactions
