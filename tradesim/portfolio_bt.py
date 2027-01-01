"""Бектест портфеля «один депозит» на історії — головна відповідь на питання «чи заробляє».

Правила ті самі, що в паперовій торгівлі (portfolio.py): один депозит, ризик RISK на угоду,
стоп-лос STOP_ATR × середній годинний розмах, не більше MAX_POS депозиту в позиції, денний
ліміт збитку, вхід лише за свіжим сигналом. Відрізняється лише виконання: угоди за ціною
закриття свічки (наживо — за поточною ціною через кілька хвилин).

Чесність: на відрізку k портфель торгує лише групами, відібраними за результатами відрізків
до k, і з параметрами, підібраними на даних до k. Тобто кожне рішення тут бот міг ухвалити
в той момент наживо. Відрізок 1 не торгується — для відбору ще немає історії поза вибіркою.
"""
from itertools import groupby

import numpy as np
import pandas as pd

from .config import ASSETS, CLASS_NAMES, COSTS
from .portfolio import ATR_N, DAY_LIMIT, DEPOSIT, MAX_POS, MIN_ORDER, RISK, STOP_ATR
from .strategies import STRATEGIES


def _atr(df):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(ATR_N).mean()


def run(frames: dict, positions: dict, fold_selection: dict, edges: list, stop_atr: float = STOP_ATR) -> dict:
    t0, t_end = edges[1], edges[-1]
    A = {}
    for a, df in frames.items():
        if a not in positions:
            continue
        atr = _atr(df)
        m = df.index >= t0
        sub = df[m]
        A[a] = {"o": sub["open"].to_numpy(), "h": sub["high"].to_numpy(), "l": sub["low"].to_numpy(),
                "c": sub["close"].to_numpy(), "atr": atr[m].to_numpy(), "idx": sub.index,
                "pos": {k: positions[a][k][m].to_numpy() for k in STRATEGIES}, "cost": COSTS[ASSETS[a][0]]}
    events = sorted(((ts, a, i) for a, d in A.items() for i, ts in enumerate(d["idx"])), key=lambda e: (e[0], e[1]))
    sel = {k: set(v) for k, v in fold_selection.items()}

    st = {"cash": DEPOSIT, "fees": 0.0}
    posn, armed, last, closed = {}, {}, {}, []

    def equity():
        return st["cash"] + sum(p["units"] * last.get(pid[0], p["entry"]) for pid, p in posn.items())

    def sell(pid, px, ts, reason):
        p = posn.pop(pid)
        gross = p["units"] * px
        fee = gross * A[pid[0]]["cost"]
        st["cash"] += gross - fee
        st["fees"] += fee
        closed.append({"asset": pid[0], "strategy": pid[1], "entry_time": p["time"].isoformat(),
                       "exit_time": ts.isoformat(), "reason": reason,
                       "pnl_usd": round(gross - fee - p["basis"], 2), "pnl": round((gross - fee) / p["basis"] - 1, 4)})

    hist, invested = [], []
    day, day_start, halted = None, DEPOSIT, False
    for ts, grp in groupby(events, key=lambda e: e[0]):
        grp = list(grp)
        k = int(np.searchsorted(edges, ts, side="right")) - 1
        selected = sel.get(k, set())
        if ts.date() != day:
            day, day_start, halted = ts.date(), equity(), False
        # 1. стоп-лоси і оновлення цін
        for _, a, i in grp:
            d = A[a]
            for pid in [p for p in posn if p[0] == a]:
                p = posn[pid]
                if i > p["i"] and d["l"][i] <= p["stop"]:
                    sell(pid, min(p["stop"], d["o"][i]), ts, "stop")
                    armed[pid] = False
            last[a] = d["c"][i]
        # 2. денний ліміт
        if not halted and equity() <= day_start * (1 - DAY_LIMIT):
            halted = True
        # 3. сигнали
        for _, a, i in grp:
            d = A[a]
            c = d["c"][i]
            for key in STRATEGIES:
                pid = (a, key)
                if pid not in selected and pid not in posn:
                    armed[pid] = False
                    continue
                sig = d["pos"][key][i] if pid in selected else 0.0
                if sig == 0:
                    armed[pid] = True
                if pid in posn:
                    if sig == 0 or halted:
                        sell(pid, c, ts, "limit" if halted and sig == 1 else "signal" if pid in selected else "dropped")
                elif sig == 1 and armed.get(pid) and not halted:
                    atr = d["atr"][i]
                    if not np.isfinite(atr) or atr <= 0:
                        continue
                    stop_dist = stop_atr * atr / c
                    if not 0 < stop_dist < 1:
                        continue
                    eq = equity()
                    size = min(eq * RISK / stop_dist, eq * MAX_POS, st["cash"])
                    if size < MIN_ORDER:
                        continue
                    fee = size * d["cost"]
                    st["cash"] -= size
                    st["fees"] += fee
                    posn[pid] = {"units": (size - fee) / c, "entry": c, "stop": c * (1 - stop_dist),
                                 "basis": size, "i": i, "time": ts}
                    armed[pid] = False
        eq = equity()
        hist.append((ts, eq))
        invested.append(1 - st["cash"] / eq if eq > 0 else 0)

    eq_s = pd.Series([e for _, e in hist], index=[t for t, _ in hist])
    days = max((t_end - t0).total_seconds() / 86400, 1)
    total = eq_s.iloc[-1] / DEPOSIT - 1
    wins = [t for t in closed if t["pnl_usd"] > 0]

    def bh(a):
        d = A[a]["c"]
        return float(d[-1] / d[0] - 1) if len(d) > 1 else 0.0

    spy = A.get("SPY")
    step = max(1, len(eq_s) // 300)
    curve_s = pd.concat([eq_s.iloc[::step], eq_s.iloc[-1:]])
    curve_s = curve_s[~curve_s.index.duplicated(keep="last")]
    spy_curve = []
    if spy is not None:
        spy_s = pd.Series(spy["c"], index=spy["idx"])
        spy_curve = [[int(t.timestamp() * 1000), round(float(v / spy_s.iloc[0] * DEPOSIT), 2)]
                     for t, v in spy_s.iloc[::max(1, len(spy_s) // 300)].items()]
    by_class = {}
    for t in closed:
        c = CLASS_NAMES[ASSETS[t["asset"]][0]]
        b = by_class.setdefault(c, {"trades": 0, "wins": 0, "pnl_usd": 0.0})
        b["trades"] += 1
        b["wins"] += t["pnl_usd"] > 0
        b["pnl_usd"] = round(b["pnl_usd"] + t["pnl_usd"], 2)
    reasons = {}
    for t in closed:
        reasons[t["reason"]] = reasons.get(t["reason"], 0) + 1
    return {
        "from": t0.isoformat(), "to": t_end.isoformat(), "deposit": DEPOSIT,
        "rules": {"risk": RISK, "stop_atr": stop_atr, "atr_n": ATR_N, "max_pos": MAX_POS, "day_limit": DAY_LIMIT},
        "selection": {str(k + 1): sorted(f"{a}|{s}" for a, s in v) for k, v in fold_selection.items()},
        "metrics": {
            "return": round(float(total), 4),
            "cagr": round(float((1 + total) ** (365 / days) - 1), 4) if total > -1 else -1.0,
            "max_dd": round(float((eq_s / eq_s.cummax() - 1).min()), 4),
            "trades": len(closed),
            "trades_per_day": round(len(closed) / days, 2),
            "win_rate": round(len(wins) / len(closed), 3) if closed else None,
            "fees": round(st["fees"], 2),
            "avg_invested": round(float(np.mean(invested)), 3) if invested else 0.0,
            "days": round(days, 1),
            "final": round(float(eq_s.iloc[-1]), 2),
        },
        "by_class": by_class,
        "exit_reasons": reasons,
        "benchmarks": {
            "spy": round(bh("SPY"), 4) if spy is not None else None,
            "equal": round(float(np.mean([bh(a) for a in A])), 4),
        },
        "curve": [[int(t.timestamp() * 1000), round(float(v), 2)] for t, v in curve_s.items()],
        "spy_curve": spy_curve,
        "trades": closed[-300:],
    }
