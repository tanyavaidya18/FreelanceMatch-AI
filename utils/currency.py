"""
Currency handling (Phase 16/17/23).

* Upwork dataset amounts (`api_jobs`) are in USD.
* Projects posted on FreelanceMatch have a plain `budget` number that is interpreted in DEFAULT_CURRENCY (INR by default).
* USD_TO_INR is a CONFIGURED approximate rate (env var), never fetched live. Anything shown to a user that depends on
  it must say the rate is approximate. Never add USD and INR amounts together without converting.
"""

from config import Config


def usd_to_inr(amount, rate=None):
    return None if amount is None else float(amount) * float(rate or Config.USD_TO_INR)


def inr_to_usd(amount, rate=None):
    return None if amount is None else float(amount) / float(rate or Config.USD_TO_INR)


def to_default_currency(amount, currency):
    """Convert `amount` in `currency` (USD/INR) to Config.DEFAULT_CURRENCY."""
    if amount is None:
        return None
    currency = (currency or Config.DEFAULT_CURRENCY).upper()
    target = Config.DEFAULT_CURRENCY.upper()
    if currency == target:
        return float(amount)
    if currency == "USD" and target == "INR":
        return usd_to_inr(amount)
    if currency == "INR" and target == "USD":
        return inr_to_usd(amount)
    return float(amount)


def rate_note():
    return f"USD amounts are converted at an approximate configured rate of 1 USD = ₹{Config.USD_TO_INR:g} (set USD_TO_INR)."
