"""Market visualization: records auction, fleet and agent events and writes an HTML report after the run.

Heavy dependencies (pandas, pyarrow) are only imported when the report is built.
"""

from market_viz.recorder import (
    MARKET_VIZ_ENV_VAR,
    create_market_viz,
    record,
    record_auction,
)

__all__ = ["MARKET_VIZ_ENV_VAR", "create_market_viz", "record", "record_auction"]
