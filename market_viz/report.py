"""Aggregate recorded tables into report.html. Every panel is optional: missing tables yield empty panels.

Re-build a report from a saved run: ``uv run python -m market_viz.report data/output/market_viz/<run_id>``
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MIN_H, MIN_D = 60, 1440  # simulation time is in minutes, t=0 is Monday 00:00
TEMPLATE = Path(__file__).with_name("template.html")


def _clean(o: Any) -> Any:
    if isinstance(o, (float, np.floating)):
        return None if math.isnan(o) or math.isinf(o) else round(float(o), 4)
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_clean(v) for v in o]
    return o


def _tc(df: pd.DataFrame, col: str = "t") -> pd.DataFrame:
    df = df.copy()
    df["h"] = (df[col] // MIN_H % 24).astype(int)
    df["d"] = (df[col] // MIN_D).astype(int)
    df["we"] = df["d"] % 7 >= 5
    return df


def _thin(df: pd.DataFrame, n: int = 2000) -> pd.DataFrame:
    return df if len(df) <= n else df.iloc[np.linspace(0, len(df) - 1, n).astype(int)]


def _by_hour(s: pd.Series) -> list:
    return [s.get(h) for h in range(24)]


def _ladder(g: pd.DataFrame, cap: int = 300) -> list[float]:
    return sorted(np.repeat(g["price"].to_numpy(float), g["capacity"].clip(lower=0)), reverse=True)[:cap]


def _n_myo(prices: list[float], n_max: int) -> int:
    """Revenue-maximizing charger count ex post (k-rule: R(n) = n * n-th highest bid)."""
    rev = [n * prices[n - 1] for n in range(1, min(len(prices), n_max) + 1)]
    return int(np.argmax(rev)) + 1 if rev and max(rev) > 0 else 0


def build(f: dict[str, pd.DataFrame], settings: dict[str, Any]) -> dict[str, Any]:
    """Return the JSON-ready data dict for template.html."""
    g = lambda k: f.get(k, pd.DataFrame())  # noqa: E731
    D: dict[str, Any] = {"meta": {"p_out": settings.get("P_OUT"), "generated": datetime.now().strftime("%Y-%m-%d %H:%M")}}
    pr, bd, dm, sl, st, ag = g("prices"), g("bid_detail"), g("demand"), g("slots"), g("stranded"), g("agent")
    au, ab, aw = g("auctions"), g("auction_bids"), g("auction_wins")

    stations = sorted(au["station"].unique().tolist()) if not au.empty else []
    D["meta"]["stations"] = stations
    D["meta"]["counts"] = {k: len(v) for k, v in f.items()}
    D["meta"]["hours"] = float(max((x["t"].max() for x in f.values() if not x.empty and "t" in x), default=0)) / MIN_H

    # Energy price
    if not pr.empty and "spot" in pr:
        pr = _tc(pr.sort_values("t"))
        pr["margin"] = pr["margin"].fillna(0.0) if "margin" in pr else 0.0
        D["p1"] = {k: _by_hour(pr[pr["we"] == w].groupby("h")["spot"].mean()) for k, w in (("wd", False), ("we", True))}
        D["p2"] = _thin(pr.assign(th=pr["t"] / MIN_H)[["th", "spot", "margin"]]).values.tolist()
        if D["meta"]["p_out"] is None and "p_out" in pr and pr["p_out"].notna().any():
            D["meta"]["p_out"] = pr["p_out"].dropna().iloc[-1]

    # Fleets
    xcol = next((c for c in ("u", "distance") if c in bd), None)  # u from the value heuristic, else distance
    if xcol and "bid" in bd:
        bd = bd.assign(fleet=bd.get("fleet", 0), reduced=bd.get("reduced", False)).fillna({"reduced": False})
        D["p3"] = _thin(bd[[xcol, "bid", "fleet", "reduced"]].dropna(subset=[xcol, "bid"]), 3000).values.tolist()
        D["p3x"] = xcol
    if not ab.empty:
        ab = _tc(ab)
        q = ab.groupby(["bidder", "h"])["price"].quantile([0.25, 0.5, 0.75]).unstack()
        D["p4"] = {b: [q.loc[(b, h)].tolist() if (b, h) in q.index else None for h in range(24)] for b in ab["bidder"].unique()}
        bidding = ab.groupby(["bidder", "t"])["capacity"].sum()
        p5 = {b: {"bid": _thin(s.reset_index(level=0, drop=True).reset_index().assign(t=lambda x: x.t / MIN_H)).values.tolist()} for b, s in bidding.groupby(level=0)}
        if not dm.empty and "candidates" in dm:
            for fl, s in dm.assign(fleet=dm.get("fleet", 0)).groupby("fleet"):
                p5.setdefault(fl, {})["cand"] = _thin(s.groupby("t")["candidates"].sum().reset_index().assign(t=lambda x: x.t / MIN_H)).values.tolist()
        D["p5"] = p5

    # Auction
    if not au.empty:
        au = _tc(au.sort_values("t"))
        D["p8"] = {s: _thin(x[["t", "cp"]].assign(t=x["t"] / MIN_H)).values.tolist() for s, x in au.groupby("station")}
        hourly = au.groupby(["d", "h"])[["offered", "demanded"]].sum().groupby("h").mean()
        D["p9"] = {c: _by_hour(hourly[c]) for c in ("offered", "demanded")}
        D["p10"] = [_by_hour(au[au["station"] == s].groupby("h")["cp"].mean()) for s in stations]
        rev = (au["cp"] * au["sold"]).groupby(au["d"]).sum()
        D["p11"] = {"days": rev.index.tolist(), "slot": rev.tolist(), "margin": [0.0] * len(rev)}
        D["p13u"] = _by_hour((au["offered"] - au["sold"]).clip(lower=0).groupby(au["h"]).sum())
    if not ab.empty:
        rounds = [(t, s, x) for (t, s), x in ab.groupby(["t", "station"])][-1500:]
        offered = au.set_index(["t", "station"])["offered"].to_dict() if not au.empty else {}
        D["p7"] = [{"t": t / MIN_H, "s": s, "n": offered.get((t, s), 0), "b": _ladder(x)} for t, s, x in rounds]
        if not aw.empty:
            bshare = ab.groupby(["station", "bidder"])["capacity"].sum() / ab.groupby("station")["capacity"].sum()
            wshare = aw.groupby(["station", "bidder"])["won"].sum() / aw.groupby("station")["won"].sum().replace(0, np.nan)
            D["p12"] = [[s, b, bshare.get((s, b)), wshare.get((s, b))] for s, b in bshare.index]

    # Slots, payments, margin revenue
    if not sl.empty and "outcome" in sl:
        sl = _tc(sl, "slot_t" if "slot_t" in sl else "t")
        D["p13"] = {o: _by_hour(sl[sl["outcome"] == o].groupby("h").size()) for o in ("on_time", "late", "missed")}
        if "p2" in D and "kwh" in sl:
            ch = pd.merge_asof(sl[sl["kwh"] > 0].sort_values("t"), pr[["t", "spot", "margin"]], on="t")
            mrev = (ch["kwh"] * ch["margin"]).groupby(ch["d"]).sum()
            if "p11" in D:
                D["p11"]["margin"] = [mrev.get(d, 0.0) for d in D["p11"]["days"]]
            if not au.empty and {"slot_t", "station"} <= set(ch):
                ch = ch.merge(au[["t", "station", "cp"]].rename(columns={"t": "slot_t"}), on=["slot_t", "station"], how="left")
                ch["pay"] = ch["cp"].fillna(0) / ch["kwh"] + ch["spot"] + ch["margin"]
                D["p6"] = _thin(ch.assign(th=ch["t"] / MIN_H)[["th", "pay"]].dropna()).values.tolist()
    # Stranded: vehicles in standby below the energy reserve without a slot, counted per auction round
    # blocked = standby, below energy reserve, no slot; stranded = blocked and nearest station out of reach
    cols = [c for c in ("blocked", "stranded") if c in dm]
    if cols:
        sd = dm.assign(fleet=dm.get("fleet", 0)).groupby(["fleet", "t"])[cols].sum().reset_index()
        D["p14"] = {str(fl): {c: _thin(x[["t", c]].assign(t=x["t"] / MIN_H)).values.tolist() for c in cols} for fl, x in sd.groupby("fleet")}
        dt = {fl: float(np.median(np.diff(x["t"]))) if len(x) > 1 else 0.0 for fl, x in sd.groupby("fleet")}
        D["p14h"] = {str(fl): {c: float((x[c] * dt[fl]).sum() / MIN_H) for c in cols} for fl, x in sd.groupby("fleet")}
    if not st.empty:  # real depletions (EnergyDepletedError), a rare special case
        D["p14t"] = st.drop(columns=[c for c in ("h", "d", "we") if c in st]).head(100).to_dict("records")

    # Agent (optional, appears once the CSO agent records rows)
    if not ag.empty:
        ag = _tc(ag.sort_values("t"))
        if "reward" in ag:
            D["a1"] = ag.groupby("d")["reward"].sum().reset_index().values.tolist()
        if "loss" in ag or "eps" in ag:
            D["a2"] = _thin(ag.reset_index()[["index"] + [c for c in ("loss", "eps") if c in ag]]).to_dict("list")
        ag["phase"] = pd.qcut(ag["t"].rank(method="first"), min(5, len(ag)), labels=False)
        lab = [f"Day {int(x['d'].min())}–{int(x['d'].max())}" for _, x in ag.groupby("phase")]
        D["a3"] = {"rows": lab, **{k: [_by_hour(x.groupby("h")[k].mean()) for _, x in ag.groupby("phase")] for k in ("n", "m") if k in ag}}
        late = ag[ag["t"] >= ag["t"].quantile(0.8)]
        if "ema_cp" in ag and late["ema_cp"].nunique() > 1:
            bins = pd.cut(late["ema_cp"], 8)
            D["a4"] = {"rows": [f"{iv.mid:.2f}" for iv in bins.cat.categories][::-1],
                       "v": [_by_hour(late[bins == iv].groupby("h")["n"].mean()) for iv in bins.cat.categories][::-1]}
        if not ab.empty and "n" in ag:
            n_max = int(ag["n_max"].max()) if "n_max" in ag else int(au["offered"].max()) if not au.empty else 50
            myo = pd.DataFrame([(t, s, _n_myo(_ladder(x), n_max)) for (t, s), x in ab.groupby(["t", "station"])], columns=["t", "station", "n_myo"])
            keys = ["t", "station"] if "station" in ag else ["t"]
            myo = myo.groupby(keys)["n_myo"].mean().reset_index()
            ag = ag.merge(myo, on=keys, how="left")
            late = ag[ag["t"] >= ag["t"].quantile(0.8)]
            D["a9"] = _by_hour((late["n"] - late["n_myo"]).groupby(late["h"]).mean())
            day = ag[ag["d"] == ag["d"].max()]
            dem = au[au["d"] == ag["d"].max()].groupby("h")["demanded"].mean() if not au.empty else pd.Series(dtype=float)
            D["a5"] = {"day": int(ag["d"].max()), "n": _by_hour(day.groupby("h")["n"].mean()), "myo": _by_hour(day.groupby("h")["n_myo"].mean()),
                       "dem": _by_hour(dem), "m": _by_hour(day.groupby("h")["m"].mean()) if "m" in day else None}
    return _clean(D)


def write_report(rows: dict[str, list[dict]] | dict[str, pd.DataFrame], out_dir: Path, settings: dict[str, Any] | None = None) -> Path:
    """Save tables as parquet (if given as rows) and write report.html into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = {k: v if isinstance(v, pd.DataFrame) else pd.DataFrame(v) for k, v in rows.items() if len(v)}
    for k, df in frames.items():
        if not (out_dir / f"{k}.parquet").exists():
            try:
                df.to_parquet(out_dir / f"{k}.parquet", index=False)
            except Exception:
                df.to_csv(out_dir / f"{k}.csv", index=False)
    data = json.dumps(build(frames, settings or {}), ensure_ascii=False).replace("</", "<\\/")
    path = out_dir / "report.html"
    path.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data), encoding="utf-8")
    return path


if __name__ == "__main__":
    run_dir = Path(sys.argv[1])
    tables = {p.stem: pd.read_parquet(p) for p in run_dir.glob("*.parquet")}
    print(write_report(tables, run_dir))  # noqa: T201
