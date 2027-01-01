"""Бектест з чесною перевіркою (версія 2).

1. Walk-forward зі спільними для всіх активів датами. Перші 40% періоду — лише навчання,
   решта 60% — 4 відрізки. Перед кожним відрізком параметри стратегії підбираються лише
   на попередній історії, потім стратегія торгує на відрізку, якого не бачила.
2. Тест на везіння: угоди стратегії, розкидані у випадковому порядку 1000 разів.
3. Відбір груп «клас × стратегія» одним правилом (SELECT_*). Для портфеля на відрізку k
   правило бачить лише результати відрізків до k — так само, як бачив би його бот наживо.
4. Бектест усього портфеля «один депозит» на відрізках 2–4 (portfolio_bt.py): той самий
   розмір позицій, стоп-лоси і денний ліміт, що й у паперовій торгівлі.
Для паперової торгівлі параметри і відбір рахуються на всій історії.
"""
import json
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, portfolio_bt
from .config import ASSETS, CLASS_NAMES, COSTS, VERSION
from .engine import curve, metrics, simulate
from .strategies import STRATEGIES, signal

OUT = Path("docs/data/backtest.json")
MIN_TRADES = 8
TRAIN0 = 0.40            # частка періоду лише для навчання
FOLDS = 4                # відрізків поза вибіркою
LUCK_SIMS = 1000
LUCKY = 0.95             # окрема комбінація «пройшла тест на везіння»
# Правило відбору групи (однакове для бектесту портфеля і для торгівлі наживо)
SELECT_MIN_SHARE = 0.6   # прибуткова щонайменше на 60% активів класу
SELECT_MIN_LUCK = 0.6    # у середньому краща за 60% випадкових двійників
# середній результат по активах групи має бути > 0


def _pick(df, key, cost):
    """Найкращі параметри за коефіцієнтом Шарпа (з мінімальною кількістю угод)."""
    best, best_score = None, -1e9
    for p in STRATEGIES[key]["grid"]:
        m = metrics(simulate(df, signal(key, df, p), cost), cost)
        score = m["sharpe"] if m["trades"] >= MIN_TRADES else m["sharpe"] - 10
        if score > best_score:
            best, best_score = p, score
    return best


def luck(sim: pd.DataFrame, cost: float, seed: int):
    """Частка випадкових стратегій (ті самі угоди в іншому порядку), які стратегія обігнала."""
    if len(sim) < 50:
        return None
    pos = sim["pos"].to_numpy()
    nxt = sim["close"].pct_change().shift(-1).fillna(0.0).to_numpy()
    edges = np.flatnonzero(np.diff(pos)) + 1
    lengths = np.diff(np.r_[0, edges, len(pos)])
    values = pos[np.r_[0, edges]]
    ones, zeros = lengths[values == 1], lengths[values == 0]
    if len(ones) < 3 or len(zeros) < 2:
        return None
    real = float(np.exp(np.log1p(sim["ret"].to_numpy()).sum()) - 1)
    rng = np.random.default_rng(seed)
    first = values[0]
    a, b = (ones, zeros) if first == 1 else (zeros, ones)
    worse = 0
    for _ in range(LUCK_SIMS):
        pa, pb = rng.permutation(a), rng.permutation(b)
        ln = np.empty(len(lengths), dtype=np.int64)
        ln[0::2], ln[1::2] = pa, pb
        vals = np.empty(len(lengths))
        vals[0::2], vals[1::2] = first, 1 - first
        p = np.repeat(vals, ln)
        turn = np.abs(np.diff(p, prepend=0.0))
        total = np.exp(np.log1p(p * nxt - turn * cost).sum()) - 1
        worse += total < real
    return round(int(worse) / LUCK_SIMS, 3)


def run_asset(asset: str, df: pd.DataFrame, edges: list):
    """Walk-forward для одного активу. Повертає (звіт для JSON, позиції walk-forward по стратегіях)."""
    cls, name, _, _ = ASSETS[asset]
    cost = COSTS[cls]
    bounds = [int(df.index.searchsorted(e)) for e in edges]
    bounds[-1] = len(df)
    b0 = bounds[0]
    oos = df.iloc[b0:]
    bh = simulate(oos, pd.Series(1.0, index=oos.index), cost)

    def part(sim, k0, k1):
        return sim.iloc[bounds[k0] - b0:bounds[k1] - b0]

    def ret(sim):
        return float((1 + sim["ret"]).prod() - 1) if len(sim) else 0.0

    res = {
        "asset": asset, "name": name, "class": cls, "class_name": CLASS_NAMES[cls], "cost": cost,
        "bars": len(df), "from": df.index[0].isoformat(), "split": oos.index[0].isoformat(),
        "to": df.index[-1].isoformat(),
        "buy_hold": {"test": metrics(bh, cost), "folds": [round(ret(part(bh, k, k + 1)), 4) for k in range(FOLDS)],
                     "curve": curve(bh)},
        "strategies": [],
    }
    positions = {}
    seed = zlib.crc32(f"{asset}".encode())
    for key, spec in STRATEGIES.items():
        pos = pd.Series(0.0, index=df.index)
        fold_params = []
        for k in range(FOLDS):
            params = _pick(df.iloc[:bounds[k]], key, cost)
            fold_params.append(params)
            # Індикатори рахуються на всій історії («розігріті»), але беруть лише минулі дані
            pos.iloc[bounds[k]:bounds[k + 1]] = signal(key, df, params).iloc[bounds[k]:bounds[k + 1]]
        positions[key] = pos
        sim = simulate(oos, pos.loc[oos.index], cost)
        m = metrics(sim, cost)
        folds = [ret(part(sim, k, k + 1)) for k in range(FOLDS)]
        # Результат і везіння «на момент перед відрізком k» — лише для відбору в портфельному бектесті
        prior = [None] + [{"ret": ret(part(sim, 0, k)), "luck": luck(part(sim, 0, k), cost, seed + k)}
                          for k in range(1, FOLDS)]
        res["strategies"].append({
            "key": key, "name": spec["name"],
            "live_params": _pick(df, key, cost),
            "fold_params": fold_params,
            "test": m,
            "folds": [round(x, 4) for x in folds],
            "folds_pos": sum(x > 0 for x in folds),
            "folds_beat": sum(x > y for x, y in zip(folds, res["buy_hold"]["folds"])),
            "luck": luck(sim, cost, seed),
            "prior": prior,
            "beats_buy_hold": m["return"] > res["buy_hold"]["test"]["return"],
            "curve": curve(sim),
        })
    return res, positions


def select(stats):
    """Правило відбору групи. stats: список {"ret", "luck"} по активах групи."""
    if len(stats) < 2:
        return False
    rets = [s["ret"] for s in stats]
    lucks = [s["luck"] for s in stats if s["luck"] is not None]
    return (float(np.mean(rets)) > 0
            and sum(r > 0 for r in rets) >= SELECT_MIN_SHARE * len(rets)
            and bool(lucks) and float(np.mean(lucks)) >= SELECT_MIN_LUCK)


def _by_group(results):
    by = {}
    for r in results:
        for s in r["strategies"]:
            by.setdefault((r["class"], s["key"]), []).append((r["asset"], s))
    return by


def _groups(results):
    """Зведення «клас × стратегія», позначки dead / selected і відбір по відрізках для портфеля."""
    groups, fold_selection = [], {k: [] for k in range(1, FOLDS)}
    for (cls, key), items in _by_group(results).items():
        xs = [s for _, s in items]
        full = [{"ret": s["test"]["return"], "luck": s["luck"]} for s in xs]
        profitable = sum(s["test"]["return"] > 0 for s in xs)
        lucks = [s["luck"] for s in xs if s["luck"] is not None]
        status = "candidate" if select(full) else "dead" if profitable == 0 else "neutral"
        for s in xs:
            s["dead"] = status == "dead"
            s["selected"] = status == "candidate"
        picked_folds = []
        for k in range(1, FOLDS):
            if select([s["prior"][k] for s in xs]):
                picked_folds.append(k + 1)
                fold_selection[k] += [(a, key) for a, _ in items]
        groups.append({
            "class": cls, "class_name": CLASS_NAMES[cls], "strategy": key, "name": STRATEGIES[key]["name"],
            "n": len(xs), "profitable": profitable, "beat": sum(s["beats_buy_hold"] for s in xs),
            "avg_return": round(float(np.mean([s["test"]["return"] for s in xs])), 4),
            "avg_luck": round(float(np.mean(lucks)), 3) if lucks else None,
            "status": status, "traded_in_folds": picked_folds,
        })
    return groups, fold_selection


def main():
    frames, errors = {}, {}
    for asset in ASSETS:
        try:
            df = data.load(asset)
            if len(df) < 1500:
                raise RuntimeError(f"замало даних ({len(df)} свічок)")
            frames[asset] = df
            print(f"▼ {asset}: {len(df)} свічок {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}")
        except Exception as e:
            errors[asset] = str(e)
            print(f"✗ {asset}: {e}")

    start = max(df.index[0] for df in frames.values())
    end = max(df.index[-1] for df in frames.values()) + pd.Timedelta(hours=1)
    edges = [start + (end - start) * (TRAIN0 + (1 - TRAIN0) * k / FOLDS) for k in range(FOLDS + 1)]
    print(f"Навчання з {start:%Y-%m-%d}, відрізки: " + ", ".join(f"{e:%Y-%m-%d}" for e in edges))

    results, positions = [], {}
    for asset, df in frames.items():
        t = time.time()
        try:
            r, pos = run_asset(asset, df, edges)
            results.append(r)
            positions[asset] = pos
            best = max(r["strategies"], key=lambda s: s["test"]["return"])
            print(f"▶ {asset}: купив-і-тримав {r['buy_hold']['test']['return']:+.1%}, "
                  f"найкраща {best['key']} {best['test']['return']:+.1%} (везіння {best['luck']}) "
                  f"({time.time() - t:.0f}с)")
        except Exception as e:
            errors[asset] = str(e)
            print(f"✗ {asset}: {e}")

    groups, fold_selection = _groups(results)
    print("\nВідбір по відрізках (лише з минулих даних):")
    for k, sel in fold_selection.items():
        print(f"  відрізок {k + 1}: {sorted({(ASSETS[a][0], s) for a, s in sel}) or 'нічого'}")
    port = portfolio_bt.run(frames, positions, fold_selection, edges)
    # Для чесності: той самий портфель із тісним стопом 2.5, з яким бот стартував у версії 2.
    # Широкий стоп обрано ПІСЛЯ того, як ми побачили цей результат, тож він частково підігнаний.
    # Для чесності: ті самі стратегії з правилами, які ми пробували раніше на цій самій історії.
    # Поточні правила обрано ПІСЛЯ того, як ми побачили ці результати, тож вони частково підігнані.
    base = {"stop_pct": None, "risk": 0.01, "max_pos": 0.15, "day_limit": 0.03, "liquidate_on_limit": True}
    port["variants"] = []
    for label, extra in [("перша версія правил: тісний стоп 2.5 × розмах, продаж усього при денному ліміті",
                          {"stop_atr": 2.5}),
                         ("друга версія: стоп 10 × розмах, продаж усього при денному ліміті", {"stop_atr": 10.0})]:
        v = portfolio_bt.run(frames, positions, fold_selection, edges, rules={**base, **extra})
        port["variants"].append({"label": label, "metrics": v["metrics"], "exit_reasons": v["exit_reasons"]})

    combos = [s for r in results for s in r["strategies"]]
    summary = {
        "combos": len(combos),
        "profitable": sum(s["test"]["return"] > 0 for s in combos),
        "beat_buy_hold": sum(s["beats_buy_hold"] for s in combos),
        "lucky": int(sum((s["luck"] or 0) >= LUCKY for s in combos)),
        "lucky_expected": round(len(combos) * (1 - LUCKY), 1),
        "candidates": sum(g["status"] == "candidate" for g in groups),
        "dead": sum(g["status"] == "dead" for g in groups),
    }
    for s in combos:
        s.pop("prior", None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "version": VERSION,
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train0": TRAIN0, "folds": FOLDS, "luck_sims": LUCK_SIMS, "lucky": LUCKY,
        "fold_edges": [e.isoformat() for e in edges],
        "select_rule": {"min_share": SELECT_MIN_SHARE, "min_luck": SELECT_MIN_LUCK},
        "summary": summary, "groups": groups, "portfolio": port, "errors": errors, "assets": results,
    }, ensure_ascii=False, separators=(",", ":"), default=float))
    print(f"\nГотово: {summary}. Помилки: {list(errors) or 'немає'}")
    for g in groups:
        print(f"  {g['status']:9} {g['class']:11} {g['strategy']:20} у плюсі {g['profitable']}/{g['n']}, "
              f"сер. {g['avg_return']:+.1%}, везіння {g['avg_luck']}, у портфелі на відрізках {g['traded_in_folds']}")
    m = port["metrics"]
    print(f"\nПОРТФЕЛЬ (відрізки 2–4): {m['return']:+.2%}, просадка {m['max_dd']:.2%}, угод {m['trades']}, "
          f"виграшних {m['win_rate']}, комісії ${m['fees']:.0f}; SPY {port['benchmarks']['spy']:+.2%}, "
          f"усі активи порівну {port['benchmarks']['equal']:+.2%}")
    for v in port["variants"]:
        t = v["metrics"]
        print(f"  {v['label']}: {t['return']:+.2%}, просадка {t['max_dd']:.2%}, угод {t['trades']}")
