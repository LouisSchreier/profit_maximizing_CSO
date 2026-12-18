"""VehicleTask for charging outside the auction at the outside price p_out (MA-LS)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from market_viz import record  # MA-LS
from simulation.tasks.base.vehicle_task import VehicleTask

if TYPE_CHECKING:
    from collections.abc import Generator

    from simpy import Event

    from simulation.context.simulation_context import SimulationContext
    from simulation.helper.types import RegionId
    from simulation.vehicle.ride_hailing_vehicle import RideHailingVehicle


class OutsideChargingTask(VehicleTask["RideHailingVehicle"]):
    """Charge at a public charger outside the auction, without capacity limit.

    The vehicle charges `kwh` over `duration` minutes and the ledger books every
    kWh at `price_per_kWh` (the outside option p_out). Relocation to the charger,
    if any, is a separate task before this one.

    Parameters
    ----------
    sim : SimulationContext
        The simulation context.
    vehicle : RideHailingVehicle
        The vehicle to charge.
    duration : float
        Charging time in minutes.
    kwh : float
        Energy to charge in kWh.
    price_per_kWh : float
        Outside price p_out in EUR/kWh.
    location : RegionId
        Where the vehicle charges (station hex, or its own hex if stranded).
    fleet : int or None
        Auction participant id of the fleet, for the report.
    """

    __slots__ = ("_duration", "_fleet", "_kwh", "_location", "_price")

    def __init__(
        self,
        sim: SimulationContext,
        vehicle: RideHailingVehicle,
        duration: float,
        kwh: float,
        price_per_kWh: float,
        location: RegionId,
        fleet: int | None = None,
    ) -> None:
        super().__init__(sim, vehicle)
        self._duration = duration
        self._kwh = kwh
        self._price = price_per_kWh
        self._location = location
        self._fleet = fleet

    def _run(self) -> Generator[Event]:
        vehicle = self._vehicle
        vehicle.wait_for_charging()
        vehicle.plug_to_charging_station()
        record("slots", slot_t=self._env.now, station=self._location, vehicle=vehicle.uid,
               kwh=self._kwh, outcome="outside", fleet=self._fleet)  # MA-LS
        yield self._env.process(
            vehicle.charge(charging_time=self._duration, price_per_kWh=self._price, charge_amount=self._kwh)
        )
        vehicle.unplug_from_charging_station()

    def get_predicted_energy_delta(self, prev_task_energy: float | None = None) -> float:
        """Energy gained by the outside charging session (kWh)."""
        return self._kwh

    def get_predicted_duration(self, prev_task_energy: float | None = None) -> float:
        """Charging time in minutes."""
        return self._duration
