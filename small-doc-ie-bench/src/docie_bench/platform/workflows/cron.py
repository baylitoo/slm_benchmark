"""Five-field cron expressions: parsing, next fire times in a timezone, and a
plain-English description.

Fields are ``minute hour day-of-month month day-of-week`` with ``*``, lists,
ranges, steps and month/day names; ``@hourly``/``@daily``/``@weekly``/
``@monthly``/``@yearly`` are accepted. As in Vixie cron, when both
day-of-month and day-of-week are restricted a day matching either fires.

Fire times are computed on the wall clock of the schedule's timezone. A wall
time skipped by a DST jump fires at the shifted instant (02:30 becomes 03:30);
a wall time that happens twice fires once, except for schedules that run every
hour, which also fire in the repeated hour.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

MONTH_NAMES = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
DAY_NAMES = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")
_DAY_LABELS = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")
_MONTH_LABELS = (
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
)  # fmt: skip

MACROS = {
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
    "@monthly": "0 0 1 * *",
    "@weekly": "0 0 * * 0",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@hourly": "0 * * * *",
}

# Feb 29 on a given weekday can be 28 years away; past that a rule never fires.
_SEARCH_DAYS = 366 * 29


class CronError(ValueError):
    pass


@dataclass(frozen=True)
class _Field:
    values: frozenset[int]
    star: bool  # every value in range
    wild: bool = False  # written starting with ``*`` (Vixie's day-field rule)


def _parse_value(token: str, lo: int, hi: int, names: tuple[str, ...] | None, offset: int) -> int:
    low = token.lower()
    if names and low in names:
        return names.index(low) + offset
    if not token.isdigit():
        raise CronError(f"invalid value {token!r}")
    value = int(token)
    if not lo <= value <= hi:
        raise CronError(f"value {value} out of range {lo}-{hi}")
    return value


def _parse_field(
    text: str, lo: int, hi: int, names: tuple[str, ...] | None = None, offset: int = 0
) -> _Field:
    values: set[int] = set()
    star = False
    for part in text.split(","):
        if not part:
            raise CronError(f"empty list item in {text!r}")
        base, _, step_text = part.partition("/")
        step = 1
        if step_text:
            if not step_text.isdigit() or int(step_text) == 0:
                raise CronError(f"invalid step {step_text!r}")
            step = int(step_text)
        if base == "*":
            start, end = lo, hi
            star = star or step == 1
        elif "-" in base:
            a, _, b = base.partition("-")
            start = _parse_value(a, lo, hi, names, offset)
            end = _parse_value(b, lo, hi, names, offset)
            if start > end:
                raise CronError(f"range {base!r} is backwards")
        else:
            start = _parse_value(base, lo, hi, names, offset)
            end = hi if step_text else start
        values.update(range(start, end + 1, step))
    return _Field(frozenset(values), star, text.startswith("*"))


@dataclass(frozen=True)
class CronExpr:
    expression: str
    minutes: _Field
    hours: _Field
    days: _Field
    months: _Field
    weekdays: _Field  # 0 = Sunday

    def _day_matches(self, day: dt.date) -> bool:
        if day.month not in self.months.values:
            return False
        dom = day.day in self.days.values
        dow = (day.isoweekday() % 7) in self.weekdays.values
        if self.days.wild or self.weekdays.wild:
            return dom and dow
        return dom or dow

    def _day_instants(self, day: dt.date, tz: ZoneInfo) -> list[dt.datetime]:
        every_hour = self.hours.star
        out: list[dt.datetime] = []
        for hour in sorted(self.hours.values):
            for minute in sorted(self.minutes.values):
                wall = dt.datetime(day.year, day.month, day.day, hour, minute)
                first = wall.replace(tzinfo=tz, fold=0).astimezone(dt.UTC)
                out.append(first)
                if every_hour:
                    second = wall.replace(tzinfo=tz, fold=1).astimezone(dt.UTC)
                    if second != first and second.astimezone(tz).replace(tzinfo=None) == wall:
                        out.append(second)
        return sorted(set(out))

    def next_after(self, after: dt.datetime, tz: str | ZoneInfo = "UTC") -> dt.datetime:
        """First fire time strictly after ``after`` (aware), as an aware UTC datetime."""
        zone = get_zone(tz) if isinstance(tz, str) else tz
        if after.tzinfo is None:
            raise CronError("after must be timezone-aware")
        after_utc = after.astimezone(dt.UTC)
        # Start a day early: a DST gap can shift a wall time past local midnight.
        day = after_utc.astimezone(zone).date() - dt.timedelta(days=1)
        for _ in range(_SEARCH_DAYS):
            if self._day_matches(day):
                for instant in self._day_instants(day, zone):
                    if instant > after_utc:
                        return instant
            day += dt.timedelta(days=1)
        raise CronError(f"{self.expression!r} never fires")

    def next_n(self, after: dt.datetime, n: int, tz: str | ZoneInfo = "UTC") -> list[dt.datetime]:
        out: list[dt.datetime] = []
        cursor = after
        for _ in range(n):
            cursor = self.next_after(cursor, tz)
            out.append(cursor)
        return out


def get_zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise CronError(f"unknown timezone {name!r}") from exc


def parse_cron(expression: str) -> CronExpr:
    text = " ".join(expression.split())
    fields = MACROS.get(text.lower(), text).split(" ")
    if len(fields) != 5:
        raise CronError("expected 5 fields: minute hour day-of-month month day-of-week")
    minute, hour, dom, month, dow = fields
    weekdays = _parse_field(dow, 0, 7, DAY_NAMES)
    if 7 in weekdays.values:  # 7 is Sunday too
        days = frozenset((weekdays.values - {7}) | {0})
        weekdays = _Field(days, len(days) == 7, weekdays.wild)
    expr = CronExpr(
        expression=text,
        minutes=_parse_field(minute, 0, 59),
        hours=_parse_field(hour, 0, 23),
        days=_parse_field(dom, 1, 31),
        months=_parse_field(month, 1, 12, MONTH_NAMES, offset=1),
        weekdays=weekdays,
    )
    # A rule like "0 0 30 2 *" parses but can never fire; reject it up front.
    expr.next_after(dt.datetime(2000, 1, 1, tzinfo=dt.UTC))
    return expr


# ------------------------------------------------------------------ describe


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _step_of(field: _Field, lo: int, hi: int) -> int | None:
    """``n`` when the field is exactly ``*/n``."""
    vals = sorted(field.values)
    if len(vals) < 2 or vals[0] != lo:
        return None
    step = vals[1] - vals[0]
    return step if vals == list(range(lo, hi + 1, step)) else None


def _days_text(expr: CronExpr) -> str:
    dows = sorted(expr.weekdays.values)
    dom_text = _join([_ordinal(d) for d in sorted(expr.days.values)])
    if expr.weekdays.star:
        day_part = "every day" if expr.days.star else f"on the {dom_text} of the month"
    else:
        if dows == [1, 2, 3, 4, 5]:
            dow_text = "every weekday"
        elif dows == [0, 6]:
            dow_text = "every weekend day"
        else:
            dow_text = "every " + _join([_DAY_LABELS[d] for d in dows])
        if expr.days.star:
            day_part = dow_text
        elif expr.days.wild or expr.weekdays.wild:  # both must match, as in _day_matches
            day_part = f"{dow_text} that is the {dom_text} of the month"
        else:
            day_part = f"on the {dom_text} of the month or {dow_text}"
    if not expr.months.star:
        day_part += " in " + _join([_MONTH_LABELS[m - 1] for m in sorted(expr.months.values)])
    return day_part


def describe(expr: CronExpr) -> str:
    """A short English rendering, e.g. ``every weekday at 08:00``."""
    minutes, hours = sorted(expr.minutes.values), sorted(expr.hours.values)
    days = _days_text(expr)
    whole_days = days == "every day"
    if expr.minutes.star and expr.hours.star:
        time_part = "every minute"
    elif (step := _step_of(expr.minutes, 0, 59)) and expr.hours.star:
        time_part = f"every {step} minutes"
    elif expr.hours.star:
        time_part = "every hour at " + _join([f":{m:02d}" for m in minutes])
    elif len(minutes) * len(hours) <= 4:
        time_part = "at " + _join([f"{h:02d}:{m:02d}" for h in hours for m in minutes])
    elif (step := _step_of(expr.hours, 0, 23)) and len(minutes) == 1:
        time_part = f"every {step} hours at :{minutes[0]:02d}"
    else:
        hour_text = _join([f"{h:02d}" for h in hours])
        time_part = f"at minute {_join([str(m) for m in minutes])} of hours {hour_text}"
    if time_part.startswith("at "):
        return f"{days} {time_part}"
    return time_part if whole_days else f"{time_part}, {days}"
