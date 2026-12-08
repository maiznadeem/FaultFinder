"""Small helpers shared by the handlers."""

from __future__ import annotations

from faultfinder.sandbox.platform import BadRequest

MAX_PAGE = 50


def page_bounds(page: int, size: int) -> tuple[int, int]:
    """(offset, limit) for a 1-based page number. Deep pages are refused rather than scanned."""
    if page < 1 or page > MAX_PAGE:
        raise BadRequest(f"page must be between 1 and {MAX_PAGE}")
    return (page - 1) * size, size


def words(text: str) -> list[str]:
    """Lower-case search words: letters and digits only, hyphens kept inside a word."""
    out: list[str] = []
    current = ""
    for ch in text.lower():
        if ch.isalnum() or (ch == "-" and current):
            current += ch
        elif current:
            out.append(current.strip("-"))
            current = ""
    if current:
        out.append(current.strip("-"))
    return [w for w in out if w]


def money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


def weight_bucket(weight_g: int) -> int:
    """Carriers price by the started half kilo, so quotes for 1.2 kg and 1.4 kg are the same quote."""
    return max(1, -(-weight_g // 500))
