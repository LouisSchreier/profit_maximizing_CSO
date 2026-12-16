"""Collects rows during the simulation. All hooks are no-ops while market_viz is disabled."""

from __future__ import annotations

import logging
import os
import webbrowser
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from simulation.simulation import Simulation

MARKET_VIZ_ENV_VAR = "UMOSIM_MARKET_VIZ"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "output" / "market_viz"

logger: Any = logging.getLogger(__name__)  # replaced by the simulation logger in create_market_viz
logger.addHandler(logging.NullHandler())
logger.propagate = False  # simulation handlers need env_time, which this logger lacks
_REC: MarketRecorder | None = None


class MarketRecorder:
    """Stores rows per table in memory and writes report + parquet files on finish."""

    def __init__(self, env: Any, out_dir: Path, settings: dict[str, Any]) -> None:
        self._env = env
        self.out_dir = out_dir
        self.settings = settings
        self.rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def log(self, table: str, **row: Any) -> None:
        row.setdefault("t", float(self._env.now))
        self.rows[table].append(row)

    def finish(self) -> Path | None:
        """Write parquet tables and report.html; open it in the browser if configured."""
        global _REC
        _REC = None
        try:
            from market_viz.report import write_report

            path = write_report(self.rows, self.out_dir, self.settings)
        except Exception:
            logger.exception("market_viz: report could not be written")
            return None
        counts = ", ".join(f"{k}={len(v)}" for k, v in sorted(self.rows.items())) or "no Data"
        logger.info("market_viz rows: %s", counts)
        logger.info("market_viz report: %s", path)
        if self.settings.get("OPEN_BROWSER", True):
            webbrowser.open(path.as_uri())
        return path


def record(table: str, **row: Any) -> None:
    """Add one row to `table`. Never raises, does nothing when disabled."""
    if _REC is None:
        return
    try:
        _REC.log(table, **row)
    except Exception:
        logger.debug("market_viz: could not record %s", table, exc_info=True)


def record_auction(state: dict[str, Any]) -> None:
    """Record one cleared auction round from SharedChargingAuction._last_auction_state."""
    if _REC is None or not state:
        return
    try:
        t = float(state["timeslot"])
        for loc, offered in state.get("available_capacity", {}).items():
            bids = state.get("bids", {}).get(loc, [])
            res = state.get("results", {}).get(loc, {})
            sold = sum(int(c) for c, _ in res.values())
            cp = max((float(p) for c, p in res.values() if c > 0), default=0.0)
            _REC.log(
                "auctions", t=t, station=str(loc), offered=int(offered),
                demanded=sum(int(b[0]) for b in bids), n_bids=len(bids), sold=sold, cp=cp,
            )
            for cap, price, bidder in bids:
                _REC.log("auction_bids", t=t, station=str(loc), bidder=int(bidder),
                         capacity=int(cap), price=float(price))
            for bidder, (cap, _) in res.items():
                _REC.log("auction_wins", t=t, station=str(loc), bidder=int(bidder), won=int(cap))
    except Exception:
        logger.debug("market_viz: could not record auction", exc_info=True)


def create_market_viz(simulation: Simulation, *, force: bool = False) -> MarketRecorder | None:
    """Return an active recorder if enabled via `force`, --market-viz or [MARKET_VIZ] ENABLED."""
    global _REC, logger
    settings = dict(getattr(simulation.config, "_data", {}).get("market_viz", {}))
    enabled = force or os.environ.get(MARKET_VIZ_ENV_VAR) == "1" or settings.get("ENABLED", False)
    if not enabled:
        return None
    try:  # use the simulation's logger, it adds env_time etc. to each record
        logger = simulation.sim.log_manager.get_system_logger("market_viz")
    except Exception:
        pass
    run_id = datetime.now().strftime("%Y%m%d%H%M%S")
    _REC = MarketRecorder(simulation.sim.env, OUTPUT_DIR / run_id, settings)
    logger.info("market_viz enabled, output: %s", _REC.out_dir)
    return _REC


def set_setting(key: str, value: Any) -> None:
    """Set a report setting from the simulation (e.g. P_OUT, LATE_MINUTES, BOUNDARY_GEOJSON in ridehailing_shared_charging_operations)."""
    if _REC is not None:
        _REC.settings[key] = value
