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

import h3
import numpy as np
import pandas as pd

MIN_H, MIN_D = 60, 1440  # simulation time is in minutes, t=0 is Monday 00:00
TEMPLATE = Path(__file__).with_name("template.html")
OUTSIDE_CAP_SHARE = 0.95  # report threshold: bids this close to p_out * E count as capped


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


def _boundary(path: Any) -> list | None:
    """Outer ring of the first (Multi)Polygon in a GeoJSON file as [[lng, lat], ...], or None."""
    if not path:
        return None
    try:
        gj = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None
    for ft in gj.get("features", [gj]):
        geo = ft.get("geometry") or {}
        ring = {"Polygon": lambda c: c[0], "MultiPolygon": lambda c: c[0][0]}.get(geo.get("type"), lambda c: None)(geo.get("coordinates"))
        if ring:
            return [[round(p[0], 5), round(p[1], 5)] for p in ring]
    return None


def _fv(v: Any) -> str:
    """Format a KPI value: strings as given, ints with separators, floats by magnitude."""
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    v = float(v)
    return f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}" if abs(v) < 100 else f"{v:,.0f}"


def _clear(prices: list[float], n: int, rule: str) -> float:
    """Uniform clearing price of unit bids: "k+1" = highest rejected bid, "k" = lowest accepted bid, 0 without scarcity."""
    p = sorted((x for x in prices if x > 0), reverse=True)
    if n <= 0 or not p:
        return 0.0
    if rule == "k+1":
        return float(p[n]) if len(p) > n else 0.0
    return float(p[min(n, len(p)) - 1])


def _dr_effect(bd: pd.DataFrame, au: pd.DataFrame, rule: str) -> pd.DataFrame | None:
    """Re-clear every round with the bids before demand reduction (static counterfactual, all else fixed)."""
    if bd.empty or au.empty or not {"slot", "cs", "bid", "bid_raw"} <= set(bd) or not bd.get("reduced", pd.Series(dtype=bool)).fillna(False).any():
        return None
    off = au.set_index(["t", "station"])[["offered", "sold"]]
    rows = []
    for (slot, cs), x in bd.groupby(["slot", "cs"]):
        if (slot, cs) not in off.index:
            continue
        n, sold = off.loc[(slot, cs)]
        rows.append((slot, cs, int(sold), _clear(x["bid"].tolist(), int(n), rule), _clear(x["bid_raw"].tolist(), int(n), rule)))
    return pd.DataFrame(rows, columns=["t", "station", "sold", "cp_dr", "cp_raw"]) if rows else None


def _kpis(f: dict[str, pd.DataFrame], D: dict[str, Any], settings: dict[str, Any]) -> dict[str, list]:
    """Key figures per report tab: {section: [[label, value, unit], ...]}."""
    g = lambda k: f.get(k, pd.DataFrame())  # noqa: E731
    pr, bd, dm, sl, st, ag, au = (g(k) for k in ("prices", "bid_detail", "demand", "slots", "stranded", "agent", "auctions"))
    K: dict[str, list] = {}
    p_out = settings.get("P_OUT")

    def add(sec: str, label: str, val: Any, unit: str = "") -> None:
        if val is None or (isinstance(val, (float, np.floating)) and not np.isfinite(val)):
            return
        K.setdefault(sec, []).append([label, f"{float(val):.1f}" if unit == "%" and not isinstance(val, str) else _fv(val), unit])

    if not pr.empty and "spot" in pr:
        p = _tc(pr)
        add("energie", "Mean spot price, weekday", p.loc[~p["we"], "spot"].mean(), "EUR/kWh")
        add("energie", "Mean spot price, weekend", p.loc[p["we"], "spot"].mean(), "EUR/kWh")
        add("energie", "Min / max hourly spot price", f"{p['spot'].min():.3f} / {p['spot'].max():.3f}", "EUR/kWh")
        if "margin" in p:
            add("energie", "Mean margin m", p["margin"].fillna(0).mean(), "EUR/kWh")
        add("energie", "Outside option p_out", p_out, "EUR/kWh")

    if not bd.empty and "bid" in bd:
        pos = bd.loc[bd["bid"] > 0, "bid"]
        add("flotten", "Evaluated bids", len(bd))
        add("flotten", "Share of positive bids", (bd["bid"] > 0).mean() * 100, "%")
        if len(pos):
            add("flotten", "Median / mean positive bid", f"{pos.median():.2f} / {pos.mean():.2f}", "EUR per charger and slot")
        if "u" in bd:
            add("flotten", "Mean urgency u", bd["u"].mean())
            add("flotten", "Share critical bids (u >= 0.99)", (bd["u"] >= 0.99).mean() * 100, "%")
            add("flotten", "Share of urgency-driven bids (u > 0)", (bd["u"] > 0).mean() * 100, "%")
        if p_out is not None and {"energy", "p"} <= set(bd):  # bid + p * E at >= 95 % of p_out * E
            e = bd["energy"].where(bd["energy"] > 0)
            at_cap = (bd["bid"] + bd["p"] * e) >= OUTSIDE_CAP_SHARE * p_out * e
            add("flotten", f"Share of bids at the p_out cap (>= {OUTSIDE_CAP_SHARE:.0%})", at_cap[e.notna()].mean() * 100, "%")
        if "reduced" in bd and "bid_raw" in bd and bd["reduced"].fillna(False).astype(bool).any():
            cut = (bd["bid_raw"] - bd["bid"]).clip(lower=0)
            add("flotten", "Mean bid reduction by demand reduction", cut.sum() / max(bd["bid_raw"].sum(), 1e-9) * 100, "% of raw bid")
            if "energy" in bd:
                add("flotten", "Mean bid reduction by demand reduction", cut.sum() / max(bd["energy"].sum(), 1e-9), "EUR/kWh")
    if not dm.empty and "candidates" in dm:
        add("flotten", "Mean charging candidates per round and fleet", dm["candidates"].mean())
    for fl, c in (D.get("p15") or {}).items():
        paid = c["slot"] + c["energy"] + c.get("outside", 0.0)
        add("flotten", f"Fleet {int(fl) + 1}: paid / at p_out", f"{paid:,.0f} / {c['out']:,.0f}", "EUR")
        if c["out"] > 0:
            add("flotten", f"Fleet {int(fl) + 1}: saving vs. p_out", (1 - paid / c["out"]) * 100, "%")
    if D.get("p6"):
        pay = np.array([r[1] for r in D["p6"]], float)
        add("flotten", "Median payment per kWh", float(np.median(pay)), "EUR/kWh")
        if p_out is not None:
            add("flotten", "Charged slots paying more than p_out", (pay > p_out).mean() * 100, "%")

    if not au.empty:
        stations = sorted(au["station"].unique().tolist())
        days = max(au["t"].max() - au["t"].min(), MIN_D) / MIN_D
        rev = float((au["cp"] * au["sold"]).sum())
        top = au.groupby("station")["cp"].mean()
        add("auktion", "Rounds (station x slot)", len(au))
        add("auktion", "Sell-through (sold / offered)", au["sold"].sum() / max(au["offered"].sum(), 1) * 100, "%")
        add("auktion", "Rounds with excess demand", (au["demanded"] > au["offered"]).mean() * 100, "%")
        add("auktion", "Mean bid-to-cover", (au["demanded"] / au["offered"].replace(0, np.nan)).mean())
        add("auktion", "Mean clearing price", au["cp"].mean(), "EUR per charger and slot")
        add("auktion", "Mean clearing price where > 0", au.loc[au["cp"] > 0, "cp"].mean(), "EUR per charger and slot")
        mrev = float(sum((D.get("p11") or {}).get("margin", []) or [0.0]))
        cso = rev + mrev
        add("auktion", "CSO revenue total (slots + margin)", cso, "EUR")
        add("auktion", "CSO revenue per day", cso / days, "EUR")
        add("auktion", "Slot / margin revenue", f"{rev:,.0f} / {mrev:,.0f}", "EUR")
        add("auktion", "CSO revenue per sold slot", cso / max(int(au["sold"].sum()), 1), "EUR")
        dr = _dr_effect(bd, au, settings.get("PRICE_RULE", "k+1"))
        if dr is not None:
            lo, hi = dr["cp_dr"].mean(), dr["cp_raw"].mean()
            add("auktion", "Mean clearing price with / without DR", f"{lo:.2f} / {hi:.2f}", "EUR per charger and slot (static counterfactual)")
            if hi > 0:
                add("auktion", "Clearing price lowered by DR", (1 - lo / hi) * 100, "%")
            add("auktion", "Rounds where DR lowered the price", (dr["cp_dr"] < dr["cp_raw"] - 1e-9).mean() * 100, "%")
            add("auktion", "Slot revenue lost to DR", float(((dr["cp_raw"] - dr["cp_dr"]) * dr["sold"]).sum()), "EUR")
        add("auktion", "Highest-price station", f"S{stations.index(top.idxmax()) + 1} ({top.max():.2f})", "EUR mean clearing price")

    if not sl.empty and "outcome" in sl:
        n_out = int((sl["outcome"] == "outside").sum())
        add("slots", "Outside charging sessions (p_out)", n_out)
        if n_out and "kwh" in sl:
            add("slots", "Energy charged outside", float(sl.loc[sl["outcome"] == "outside", "kwh"].sum()), "kWh")
        sl = sl[sl["outcome"] != "outside"]
        n = max(len(sl), 1)
        vc = sl["outcome"].value_counts()
        add("slots", "Auction charging records", len(sl))
        for o, lab in (("on_time", "On time"), ("late", "Late"), ("missed", "Missed")):
            add("slots", f"{lab} (of records)", vc.get(o, 0) / n * 100, "%")
        if not au.empty:
            sold = int(au["sold"].sum())
            add("slots", "Won, not used (of sold)", max(sold - n, 0) / max(sold, 1) * 100, "%")
        if "kwh" in sl:
            add("slots", "Energy charged", float(sl["kwh"].sum()), "kWh")
    for fl, v in (D.get("p14h") or {}).items():
        lab = f"Fleet {int(fl) + 1}" if str(fl).lstrip("-").isdigit() else f"Fleet {fl}"
        add("slots", f"{lab}: blocked / stranded", f"{v.get('blocked', 0):,.0f} / {v.get('stranded', 0):,.0f}", "vehicle-hours")
    if not sl.empty or "p14" in D:
        add("slots", "Actual depletions", len(st))

    if not ag.empty:
        if "reward" in ag:
            a = _tc(ag)
            add("agent", "Total reward", float(a["reward"].sum()))
            add("agent", "Reward on last day", float(a.loc[a["d"] == a["d"].max(), "reward"].sum()))
        for k, lab, unit in (("n", "Mean chargers offered n", ""), ("m", "Mean margin m", "EUR/kWh"), ("eps", "Last epsilon", "")):
            if k in ag:
                add("agent", lab, float(ag[k].dropna().iloc[-1] if k == "eps" else ag[k].mean()), unit)
    return K


def build(f: dict[str, pd.DataFrame], settings: dict[str, Any]) -> dict[str, Any]:
    """Return the JSON-ready data dict for template.html."""
    # late = more than LATE_MINUTES after slot start (default 10), else on time; raw t / slot_t stay untouched
    late_min = settings.get("LATE_MINUTES", 10)
    p_out = settings.get("P_OUT")
    s0 = f.get("slots", pd.DataFrame())
    if not s0.empty and {"outcome", "t", "slot_t"} <= set(s0):
        s0 = s0.copy()
        m = s0["outcome"].isin(["on_time", "late"])
        s0.loc[m, "outcome"] = np.where(s0.loc[m, "t"] - s0.loc[m, "slot_t"] > late_min, "late", "on_time")
        f = {**f, "slots": s0}
    g = lambda k: f.get(k, pd.DataFrame())  # noqa: E731
    D: dict[str, Any] = {"meta": {"p_out": p_out, "generated": datetime.now().strftime("%Y-%m-%d %H:%M")}}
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
        if {"energy", "p"} <= set(bd):  # bid per kWh needs the planned energy E and the slot price p
            D["p3k"] = _thin(bd[[xcol, "bid", "energy", "p", "fleet", "reduced"]].dropna(subset=[xcol, "bid", "energy"]), 3000).values.tolist()
            if "t" in bd:  # panel 6b: willingness to pay per kWh over time
                k = bd[bd["energy"] > 0].sort_values("t")
                D["p6b"] = _thin(k.assign(th=k["t"] / MIN_H, w=k["bid"] / k["energy"] + k["p"])[["th", "w"]].dropna(), 3000).values.tolist()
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

    # Learned profit rates per H3 zone (map), recorded once at the end of the warm-up
    rt = g("rates")
    if not rt.empty and {"zone", "h", "we", "rate"} <= set(rt):
        rt = rt.assign(fleet=rt.get("fleet", 0), we=rt["we"].astype(int).astype(str), h=rt["h"].astype(int))
        hexes = {z: [[round(lng, 5), round(lat, 5)] for lat, lng in h3.cell_to_boundary(z)] for z in set(rt["zone"]) | set(stations)}
        r: dict = {}
        for (fl, we, z), x in rt.groupby(["fleet", "we", "zone"]):
            r.setdefault(str(int(fl)), {}).setdefault(we, {})[z] = _by_hour(x.groupby("h")["rate"].mean())
        D["m1"] = {"hex": hexes, "st": [z for z in stations if z in hexes], "r": r, "bbox": _boundary(settings.get("BOUNDARY_GEOJSON"))}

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
        cps = au.set_index(["t", "station"])["cp"].to_dict() if not au.empty else {}
        D["p7"] = [{"t": t / MIN_H, "s": s, "n": offered.get((t, s), 0), "cp": cps.get((t, s)), "b": _ladder(x)} for t, s, x in rounds]
        if not aw.empty:
            bshare = ab.groupby(["station", "bidder"])["capacity"].sum() / ab.groupby("station")["capacity"].sum()
            wshare = aw.groupby(["station", "bidder"])["won"].sum() / aw.groupby("station")["won"].sum().replace(0, np.nan)
            D["p12"] = [[s, b, bshare.get((s, b)), wshare.get((s, b))] for s, b in bshare.index]

    # Slots, payments, margin revenue
    if not sl.empty and "outcome" in sl:
        sl = _tc(sl, "slot_t" if "slot_t" in sl else "t")
        D["p13"] = {o: _by_hour(sl[sl["outcome"] == o].groupby("h").size()) for o in ("on_time", "late", "missed", "outside")}
        outside = sl[sl["outcome"] == "outside"]
        sl = sl[sl["outcome"] != "outside"]  # auction slots only from here on
        if not au.empty:  # won slots without any charging record
            used = sl.groupby("h").size()
            sold = au.groupby("h")["sold"].sum()
            D["p13"]["unused"] = _by_hour((sold - used.reindex(sold.index, fill_value=0)).clip(lower=0))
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

    # Charging cost per fleet vs. static outside option (needs fleet in the slots records)
    raw = g("slots")
    if not raw.empty and {"fleet", "kwh"} <= set(raw) and not aw.empty and not au.empty and p_out is not None:
        pay = aw.merge(au[["t", "station", "cp"]], on=["t", "station"], how="left")
        slot_cost = (pay["won"] * pay["cp"].fillna(0)).groupby(pay["bidder"]).sum()
        raw = raw[raw["fleet"].notna()]
        out_kwh = raw[raw["outcome"] == "outside"].groupby(raw["fleet"].astype(int))["kwh"].sum() if "outcome" in raw else pd.Series(dtype=float)
        ch = raw[(raw["kwh"] > 0) & (raw.get("outcome", "") != "outside")].sort_values("t")
        if not pr.empty and "spot" in pr:
            ch = pd.merge_asof(ch, pr[["t", "spot", "margin"]].sort_values("t"), on="t")
            ch["p"] = ch["spot"] + ch["margin"].fillna(0)
        else:
            ch["p"] = 0.0
        energy = (ch["kwh"] * ch["p"]).groupby(ch["fleet"].astype(int)).sum()
        kwh = ch.groupby(ch["fleet"].astype(int))["kwh"].sum()
        D["p15"] = {str(int(b)): {"slot": float(slot_cost.get(b, 0.0)), "energy": float(energy.get(b, 0.0)),
                                  "outside": float(out_kwh.get(b, 0.0) * p_out),
                                  "out": float((kwh.get(b, 0.0) + out_kwh.get(b, 0.0)) * p_out), "kwh": float(kwh.get(b, 0.0))}
                    for b in sorted(set(slot_cost.index.astype(int)) | set(kwh.index) | set(out_kwh.index))}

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
    D["kpi"] = _kpis(f, D, settings)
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
