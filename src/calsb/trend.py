"""Trend fitting utilities for published benchmark series."""

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from scipy.stats import t


@dataclass(frozen=True)
class HistoryPoint:
    """A series observation with accuracy stored in percentage points."""

    model: str
    release_date: date
    accuracy: float


def decimal_year(day: date) -> float:
    """Convert a date to a decimal year using its zero-based day of year."""
    first_day = date(day.year, 1, 1)
    days_in_year = (date(day.year + 1, 1, 1) - first_day).days
    return day.year + (day - first_day).days / days_in_year


def prediction_interval(
    xs: Sequence[float],
    ys: Sequence[float],
    x0: float,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Fit OLS and return the point estimate and two-sided prediction interval."""
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length")
    n = len(xs)
    if n < 3:
        raise ValueError("at least three observations are required")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")

    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    x_ss = sum((x - x_mean) ** 2 for x in xs)
    if x_ss == 0:
        raise ValueError("xs must contain more than one distinct value")

    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True)) / x_ss
    intercept = y_mean - slope * x_mean
    point = intercept + slope * x0

    residual_ss = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    standard_error = (residual_ss / (n - 2)) ** 0.5
    half_width = (
        t.ppf((1 + level) / 2, n - 2)
        * standard_error
        * (1 + 1 / n + (x0 - x_mean) ** 2 / x_ss) ** 0.5
    )
    return point, point - half_width, point + half_width


def in_band(score: float, lower: float, upper: float) -> bool:
    """Return whether score lies on or between the band limits."""
    return lower <= score <= upper


def load_series(
    csv_path: str | Path,
    models: Sequence[str] | None = None,
) -> list[HistoryPoint]:
    """Load a CSV series, converting accuracy fractions to percentage points."""
    with Path(csv_path).open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"model", "release_date", "accuracy"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")
        points = [
            HistoryPoint(
                model=row["model"],
                release_date=date.fromisoformat(row["release_date"]),
                accuracy=float(row["accuracy"]) * 100,
            )
            for row in reader
        ]

    if models is not None:
        available = {point.model for point in points}
        missing = set(models) - available
        if missing:
            raise ValueError(f"models not found in series: {', '.join(sorted(missing))}")
        selected = set(models)
        points = [point for point in points if point.model in selected]
    return sorted(points, key=lambda point: point.release_date)


def fit_band(
    history: Sequence[HistoryPoint],
    next_release: date,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Fit a prediction band in decimal years and percentage points."""
    return prediction_interval(
        [decimal_year(point.release_date) for point in history],
        [point.accuracy for point in history],
        decimal_year(next_release),
        level,
    )
