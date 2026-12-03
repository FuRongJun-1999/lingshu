"""Paired one-step forecast and last-observation errors in caller-supplied units."""

import math
from collections import Counter, defaultdict


class ForecastComparison:
    """Score both predictions against the same subsequent observation."""

    MISSING = ("unobserved", "pending", "beyond_end", "unqualified")

    def __init__(self, units):
        self.units = units
        self.groups = defaultdict(Counter)

    def verify(self, group, predicted, held, observed):
        error = math.dist(predicted, observed)
        hold_error = math.dist(held, observed)
        if not math.isfinite(error) or not math.isfinite(hold_error):
            raise ValueError("forecast comparison requires finite distances")
        counts = self.groups[group]
        counts["verified"] += 1
        counts["error_sum"] += error
        counts["hold_sum"] += hold_error

    def miss(self, group, reason):
        if reason not in self.MISSING:
            raise ValueError(f"unknown forecast outcome: {reason}")
        self.groups[group][reason] += 1

    @classmethod
    def _metrics(cls, counts):
        verified = counts["verified"]
        missing = {reason: counts[reason] for reason in cls.MISSING}
        return {"issued": verified + sum(missing.values()), "verified": verified, **missing,
                "mean_error": counts["error_sum"] / verified if verified else None,
                "mean_hold_error": counts["hold_sum"] / verified if verified else None,
                "skill_vs_hold": 1 - counts["error_sum"] / counts["hold_sum"] if counts["hold_sum"] else None}

    def report(self):
        totals = Counter()
        for counts in self.groups.values():
            totals.update(counts)
        return {"units": self.units, "horizon_frames": 1, "overall": self._metrics(totals),
                "by_group": {group: self._metrics(self.groups[group]) for group in sorted(self.groups)}}
