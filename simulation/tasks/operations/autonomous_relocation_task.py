"""Vehicle task for relocating an autonomous vehicle."""

from __future__ import annotations

from typing import TYPE_CHECKING

from simulation.infrastructure.route import Route
from simulation.tasks.base.vehicle_task import VehicleTask

if TYPE_CHECKING:
    from collections.abc import Generator

    from simpy import Event

    from simulation.context.simulation_context import SimulationContext
    from simulation.environment.geodesic_position import GeodesicPosition
    from simulation.vehicle.ride_hailing_vehicle import RideHailingVehicle


class AutonomousRelocationTask(VehicleTask["RideHailingVehicle"]):
    """Relocates an autonomous vehicle to a destination.

    Parameters
    ----------
    sim : SimulationContext
        The simulation context.
    vehicle : RideHailingVehicle
        The vehicle to relocate.
    destination : GeodesicPosition
        The destination position for the vehicle.
    distance : float
        Pre-calculated distance to destination (in meters).
    """

    __slots__ = ("_distance",)

    def __init__(
        self,
        sim: SimulationContext,
        vehicle: RideHailingVehicle,
        destination: GeodesicPosition,
        distance: float,
    ) -> None:
        super().__init__(sim, vehicle, destination)
        self._distance = distance

    def _run(self) -> Generator[Event]:
        """Relocate vehicle to destination.

        Yields
        ------
        Event
            Events during relocation.
        """
        destination = self._destination
        if destination is None:
            raise ValueError("AutonomousRelocationTask requires a destination")

        if self._vehicle.position == destination:
            self.logger.debug(
                "Vehicle %s is already at the destination %s. No relocation needed.",
                self._vehicle.uid,
                destination,
            )
            return

        self.logger.debug(
            "Autonomously relocating vehicle %s to %s (%.0f m).",
            self._vehicle.uid,
            destination,
            self._distance,
        )

        relocation_route = Route(origin=self._vehicle.position, destination=destination)

        try:
            assert relocation_route.distance == self._distance
        except AssertionError:
            self.logger.error(
                "Distance mismatch for vehicle relocation %s: expected %.0f m, got %.0f m.",
                self._vehicle.uid,
                self._distance,
                relocation_route.distance,
            )
            raise

        yield from self._vehicle.relocate(relocation_route)

    def get_predicted_energy_delta(
        self, prev_task_energy: float | None = None
    ) -> float:
        """Calculate predicted energy for relocation.

        Parameters
        ----------
        prev_task_energy : float or None
            Unused; relocation energy depends on distance only.

        Returns
        -------
        float
            Predicted energy delta in kWh for relocating to destination.
        """
        energy_required = self._vehicle.energy_system.calculate_energy_required(
            self._distance
        )
        return -energy_required

    def get_predicted_duration(self, prev_task_energy: float | None = None) -> float:
        """Calculate predicted duration for relocation.

        Parameters
        ----------
        prev_task_energy : float or None
            Unused; relocation duration depends on distance only.

        Returns
        -------
        float
            Predicted duration in minutes based on distance and velocity.
        """
        return self._vehicle.calculate_travel_time(self._distance)




from simulation.helper.exceptions import EnergyDepletedError
from simulation.helper.vehicle_states import VehicleStates


class SafeRelocationTask(AutonomousRelocationTask):  # MA-LS
    """A depleted battery strands only this vehicle, in STANDBY."""

    __slots__ = ()

    def _run(self):
        try:
            yield from super()._run()
        except EnergyDepletedError:
            self._vehicle._set_state(VehicleStates.STANDBY)  # noqa: SLF001
            self._vehicle.cancel_queued_user_reservation("battery depleted")
            self._abort()