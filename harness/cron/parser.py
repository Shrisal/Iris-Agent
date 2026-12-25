"""Pure-Python 5-field cron & natural-language schedule parser."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

_DAY_MAP: dict[str, int] = {
    "sunday": 0,
    "sun": 0,
    "monday": 1,
    "mon": 1,
    "tuesday": 2,
    "tue": 2,
    "wednesday": 3,
    "wed": 3,
    "thursday": 4,
    "thu": 4,
    "friday": 5,
    "fri": 5,
    "saturday": 6,
    "sat": 6,
}

_TIME_RE = r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?"
_IN_INTERVAL_RE = re.compile(r"^in\s+(\d+)\s+(minute|minutes|min|mins|hour|hours|hr|hrs)$", re.IGNORECASE)
_EVERY_INTERVAL_RE = re.compile(r"^every\s+(\d+)\s+(minute|minutes|min|mins|hour|hours|hr|hrs)$", re.IGNORECASE)
_EVERY_DAY_RE = re.compile(rf"^(?:every\s+day|daily)\s+(?:at\s+)?{_TIME_RE}$", re.IGNORECASE)
_EVERY_WEEKDAY_RE = re.compile(rf"^every\s+weekday\s+(?:at\s+)?{_TIME_RE}$", re.IGNORECASE)
_EVERY_DOW_RE = re.compile(
    rf"^every\s+(sunday|sun|monday|mon|tuesday|tue|wednesday|wed|thursday|thu|friday|fri|saturday|sat)\s+(?:at\s+)?{_TIME_RE}$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedSchedule:
    """Normalized cron expression or one-shot schedule."""

    cron_expr: str
    one_shot: bool
    next_run_ts: float
    normalized: str


def _parse_time_parts(hour_s: str, min_s: str | None, ampm: str | None) -> tuple[int, int]:
    hour = int(hour_s)
    minute = int(min_s) if min_s else 0
    if ampm:
        ap = ampm.lower()
        if ap == "pm" and hour != 12:
            hour += 12
        elif ap == "am" and hour == 12:
            hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid time: {hour}:{minute:02d}")
    return hour, minute


def _parse_cron_field(field: str, min_val: int, max_val: int) -> set[int]:
    values: set[int] = set()
    for part in field.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError(f"Invalid step in cron field '{field}'")
        else:
            base = part

        if base == "*":
            lo, hi = min_val, max_val
        elif "-" in base:
            lo_s, hi_s = base.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
        else:
            val = int(base)
            lo, hi = val, val
        if lo < min_val or hi > max_val or lo > hi:
            raise ValueError(f"Value out of range in cron field '{field}' ({min_val}-{max_val})")
        values.update(range(lo, hi + 1, step))
    if not values:
        raise ValueError(f"Empty cron field '{field}'")
    return values


def compute_next_run(cron_expr: str, after: dt.datetime | None = None) -> float:
    """Compute the next UTC UNIX timestamp matching a 5-field cron expression."""
    fields = cron_expr.strip().split()
    if len(fields) != 5:
        raise ValueError(f"Expected 5-field cron expression, got '{cron_expr}'")
    minutes = _parse_cron_field(fields[0], 0, 59)
    hours = _parse_cron_field(fields[1], 0, 23)
    doms = _parse_cron_field(fields[2], 1, 31)
    months = _parse_cron_field(fields[3], 1, 12)
    dows = _parse_cron_field(fields[4], 0, 6)  # 0=Sunday .. 6=Saturday

    base = after or dt.datetime.now(dt.timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=dt.timezone.utc)
    cursor = (base.replace(second=0, microsecond=0)) + dt.timedelta(minutes=1)
    limit = cursor + dt.timedelta(days=366)

    while cursor <= limit:
        if cursor.month not in months:
            if cursor.month == 12:
                cursor = cursor.replace(year=cursor.year + 1, month=1, day=1, hour=0, minute=0)
            else:
                cursor = cursor.replace(month=cursor.month + 1, day=1, hour=0, minute=0)
            continue
        cron_dow = (cursor.weekday() + 1) % 7  # Python Monday=0 -> Cron Sunday=0
        if cursor.day not in doms or cron_dow not in dows:
            cursor = (cursor + dt.timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if cursor.hour not in hours:
            cursor = (cursor + dt.timedelta(hours=1)).replace(minute=0)
            continue
        if cursor.minute not in minutes:
            cursor += dt.timedelta(minutes=1)
            continue
        return cursor.timestamp()

    raise ValueError(f"No matching run found within 366 days for '{cron_expr}'")


def parse_schedule(expr: str, *, now: dt.datetime | None = None) -> ParsedSchedule:
    """Parse either a 5-field cron expression or a natural-language schedule phrase."""
    cleaned = (expr or "").strip()
    if not cleaned:
        raise ValueError("Schedule expression cannot be empty.")
    base = now or dt.datetime.now(dt.timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=dt.timezone.utc)

    # 1. Raw 5-field cron
    if len(cleaned.split()) == 5 and all(re.match(r"^[\d*/,_-]+$", tok) for tok in cleaned.split()):
        nxt = compute_next_run(cleaned, after=base)
        return ParsedSchedule(cron_expr=cleaned, one_shot=False, next_run_ts=nxt, normalized=cleaned)

    low = cleaned.lower()
    if low == "hourly":
        cron = "0 * * * *"
        return ParsedSchedule(cron, False, compute_next_run(cron, base), cron)
    if low == "daily":
        cron = "0 9 * * *"
        return ParsedSchedule(cron, False, compute_next_run(cron, base), cron)

    # 2. One-shot: "in N minutes" / "in N hours"
    m_in = _IN_INTERVAL_RE.match(cleaned)
    if m_in:
        amount = int(m_in.group(1))
        if amount <= 0:
            raise ValueError("Interval must be positive.")
        unit = m_in.group(2).lower()
        delta = dt.timedelta(hours=amount) if unit.startswith(("h", "hr")) else dt.timedelta(minutes=amount)
        target = base + delta
        return ParsedSchedule(
            cron_expr="",
            one_shot=True,
            next_run_ts=target.timestamp(),
            normalized=f"once at {target.isoformat()}",
        )

    # 3. Recurring interval: "every N minutes" / "every N hours"
    m_ev = _EVERY_INTERVAL_RE.match(cleaned)
    if m_ev:
        amount = int(m_ev.group(1))
        unit = m_ev.group(2).lower()
        if amount <= 0:
            raise ValueError("Interval must be positive.")
        if unit.startswith(("h", "hr")):
            cron = f"0 */{min(amount, 23)} * * *"
        else:
            cron = f"*/{min(amount, 59)} * * * *"
        return ParsedSchedule(cron, False, compute_next_run(cron, base), cron)

    # 4. "every day at 8:30am" / "daily at 9pm"
    m_day = _EVERY_DAY_RE.match(cleaned)
    if m_day:
        h, mi = _parse_time_parts(m_day.group(1), m_day.group(2), m_day.group(3))
        cron = f"{mi} {h} * * *"
        return ParsedSchedule(cron, False, compute_next_run(cron, base), cron)

    # 5. "every weekday at 8:30am"
    m_wd = _EVERY_WEEKDAY_RE.match(cleaned)
    if m_wd:
        h, mi = _parse_time_parts(m_wd.group(1), m_wd.group(2), m_wd.group(3))
        cron = f"{mi} {h} * * 1-5"
        return ParsedSchedule(cron, False, compute_next_run(cron, base), cron)

    # 6. "every Sunday at 6pm"
    m_dow = _EVERY_DOW_RE.match(cleaned)
    if m_dow:
        dow = _DAY_MAP[m_dow.group(1).lower()]
        h, mi = _parse_time_parts(m_dow.group(2), m_dow.group(3), m_dow.group(4))
        cron = f"{mi} {h} * * {dow}"
        return ParsedSchedule(cron, False, compute_next_run(cron, base), cron)

    raise ValueError(
        f"Could not parse schedule '{expr}'. Use 5-field cron (e.g. '30 8 * * 1-5') or "
        "phrases like 'every weekday at 8:30am', 'every 15 minutes', 'in 45 minutes'."
    )
