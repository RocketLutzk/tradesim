"""Що торгуємо і скільки коштує угода. Версія 2: без крипти, ширший набір активів."""

VERSION = 2

# key: (клас активу, назва для людей, символ Binance або None, тікер Yahoo)
ASSETS = {
    # Фонди та акції США (торгуються ~7 год на день у будні)
    "SPY": ("stocks", "S&P 500 (SPY)", None, "SPY"),
    "QQQ": ("stocks", "Nasdaq 100 (QQQ)", None, "QQQ"),
    "IWM": ("stocks", "Russell 2000 (IWM)", None, "IWM"),
    "DIA": ("stocks", "Dow Jones (DIA)", None, "DIA"),
    "XLK": ("stocks", "Технології (XLK)", None, "XLK"),
    "XLF": ("stocks", "Фінанси (XLF)", None, "XLF"),
    "XLE": ("stocks", "Енергетика (XLE)", None, "XLE"),
    "AAPL": ("stocks", "Apple", None, "AAPL"),
    "MSFT": ("stocks", "Microsoft", None, "MSFT"),
    "NVDA": ("stocks", "Nvidia", None, "NVDA"),
    "AMZN": ("stocks", "Amazon", None, "AMZN"),
    "GOOGL": ("stocks", "Alphabet", None, "GOOGL"),
    "META": ("stocks", "Meta", None, "META"),
    "TSLA": ("stocks", "Tesla", None, "TSLA"),
    # Сировина (ф'ючерси)
    "GOLD": ("commodities", "Золото", None, "GC=F"),
    "SILVER": ("commodities", "Срібло", None, "SI=F"),
    "OIL": ("commodities", "Нафта WTI", None, "CL=F"),
    "COPPER": ("commodities", "Мідь", None, "HG=F"),
    # Форекс
    "EURUSD": ("forex", "EUR/USD", None, "EURUSD=X"),
    "GBPUSD": ("forex", "GBP/USD", None, "GBPUSD=X"),
    "USDJPY": ("forex", "USD/JPY", None, "USDJPY=X"),
    "AUDUSD": ("forex", "AUD/USD", None, "AUDUSD=X"),
    "USDCAD": ("forex", "USD/CAD", None, "USDCAD=X"),
    "USDCHF": ("forex", "USD/CHF", None, "USDCHF=X"),
}

CLASS_NAMES = {
    "stocks": "Акції",
    "commodities": "Сировина",
    "forex": "Форекс",
}

# Витрати на ОДНУ сторону угоди (купівля або продаж): комісія + спред/проковзування.
# Свідомо трохи песимістично: краще недооцінити стратегію, ніж переоцінити.
COSTS = {
    "stocks": 0.0003 + 0.0002,
    "commodities": 0.0003 + 0.0002,
    "forex": 0.0001 + 0.0001,
}

START_CAPITAL = 1000.0   # віртуальний депозит на кожну пару «стратегія × актив»
