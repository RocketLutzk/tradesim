"""Торгові стратегії. Кожна повертає позицію 0/1 (поза ринком / купили) на закритті кожної свічки.

Версія 2. За 6 тижнів наживо і в бектестах трендові стратегії (EMA, MACD, пробій) програли,
а трохи заробляли лише стратегії «на відскок» на акціях і сировині. Тому тут лише відскок:
  * дві базові версії з v1 (для порівняння);
  * дві нові: швидкий RSI і Боллінджер, обидва з фільтром тренду (купуємо просадку лише
    тоді, коли ціна вище довгої середньої) і обмеженням часу в угоді.
Тільки лонг, без плеча. Усі індикатори рахуються лише з минулих даних.
"""
from itertools import product

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:  # без numba працює так само, тільки повільніше
    def njit(*a, **k):
        return (lambda f: f) if not a or not callable(a[0]) else a[0]


def _rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


@njit(cache=True)
def _loop(entry, exit_, max_hold):
    out = np.zeros(len(entry))
    pos, held, blocked = 0, 0, False
    for i in range(len(entry)):
        if pos == 1:
            held += 1
            if exit_[i]:
                pos = 0
            elif max_hold > 0 and held >= max_hold:
                pos, blocked = 0, True     # вийшли за часом — чекаємо, поки умова входу зникне
        elif blocked:
            blocked = bool(entry[i])
        elif entry[i] and not exit_[i]:
            pos, held = 1, 0
        out[i] = pos
    return out


def _state(entry: pd.Series, exit_: pd.Series, max_hold: int = 0) -> pd.Series:
    """Сигнали входу/виходу → позиція. max_hold: вийти примусово через стільки свічок (0 — без ліміту)."""
    pos = _loop(entry.to_numpy(dtype=np.bool_), exit_.to_numpy(dtype=np.bool_), int(max_hold))
    return pd.Series(pos, index=entry.index)


def _uptrend(close, trend):
    if not trend:
        return pd.Series(True, index=close.index)
    return close > close.rolling(trend).mean()


def rsi_reversion(df, low, high):
    r = _rsi(df["close"], 14)
    return _state(r < low, r > high)


def bollinger_reversion(df, period, k):
    c = df["close"]
    mid = c.rolling(period).mean()
    sd = c.rolling(period).std()
    return _state(c < mid - k * sd, c > mid)


def rsi_fast_trend(df, n, low, trend, max_hold):
    c = df["close"]
    r = _rsi(c, n)
    return _state((r < low) & _uptrend(c, trend), r > 65, max_hold)


def bollinger_trend(df, period, k, trend, max_hold):
    c = df["close"]
    mid = c.rolling(period).mean()
    sd = c.rolling(period).std()
    return _state((c < mid - k * sd) & _uptrend(c, trend), c > mid, max_hold)


def _grid(**kw):
    keys = list(kw)
    return [dict(zip(keys, v)) for v in product(*kw.values())]


STRATEGIES = {
    "rsi_reversion": {
        "name": "RSI (відскок)",
        "fn": rsi_reversion,
        "grid": _grid(low=[20, 25, 30, 35], high=[50, 60, 70]),
    },
    "bollinger_reversion": {
        "name": "Боллінджер (відскок)",
        "fn": bollinger_reversion,
        "grid": _grid(period=[20, 48, 96], k=[1.5, 2.0, 2.5]),
    },
    "rsi_fast_trend": {
        "name": "Швидкий RSI + тренд",
        "fn": rsi_fast_trend,
        "grid": _grid(n=[2, 4], low=[10, 20], trend=[0, 200], max_hold=[8, 24]),
    },
    "bollinger_trend": {
        "name": "Боллінджер + тренд",
        "fn": bollinger_trend,
        "grid": _grid(period=[20, 48], k=[2.0, 2.5], trend=[0, 200], max_hold=[8, 24]),
    },
}


def signal(key, df, params):
    return STRATEGIES[key]["fn"](df, **params)
