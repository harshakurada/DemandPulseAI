"""Small shared helpers: safe math, formatting. No business logic lives here."""

from __future__ import annotations


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide without raising on a zero or near-zero denominator."""
    if denominator is None or abs(denominator) < 1e-9:
        return default
    return numerator / denominator


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def format_currency(value: float, symbol: str = "₹") -> str:
    return f"{symbol}{value:,.0f}"


def format_number(value: float, decimals: int = 0) -> str:
    return f"{value:,.{decimals}f}"


def format_percent(value: float, decimals: int = 1) -> str:
    return f"{value:+.{decimals}f}%"


def pct_change(old: float, new: float) -> float:
    return safe_divide((new - old) * 100.0, abs(old), default=0.0)
