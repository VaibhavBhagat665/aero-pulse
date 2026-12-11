"""Apply the benchmark promotion criteria to models scored on the same test set."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite


MINIMUM_SCORE_IMPROVEMENT = 0.03


@dataclass(frozen=True)
class PromotionCheck:
    metric: str
    champion: float
    challenger: float
    requirement: str
    passed: bool


def promotion_checks(
    champion: Mapping[str, float],
    challenger: Mapping[str, float],
) -> tuple[PromotionCheck, ...]:
    """Compare two entries from a single benchmark report without changing the registry."""

    def values(metric: str, upper_bound: float) -> tuple[float, float]:
        try:
            pair = float(champion[metric]), float(challenger[metric])
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f"Both models need a numeric {metric} result.") from error
        if any(not isfinite(value) or not 0 <= value <= upper_bound for value in pair):
            raise ValueError(f"Both models need valid {metric} results.")
        return pair

    champion_score, challenger_score = values("nasa_score", float("inf"))
    champion_late, challenger_late = values("late_rate", 1.0)
    champion_coverage, challenger_coverage = values("coverage", 1.0)
    return (
        PromotionCheck(
            "NASA score", champion_score, challenger_score,
            f"More than {MINIMUM_SCORE_IMPROVEMENT:.0%} lower",
            challenger_score < champion_score * (1 - MINIMUM_SCORE_IMPROVEMENT),
        ),
        PromotionCheck("Late forecasts", champion_late, challenger_late,
                       "No increase", challenger_late <= champion_late),
        PromotionCheck("Observed coverage", champion_coverage, challenger_coverage,
                       "No decrease", challenger_coverage >= champion_coverage),
    )
