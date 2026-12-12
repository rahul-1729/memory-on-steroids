import math
from datetime import datetime

from memory_on_steroids.lifecycle.base import LifecycleStrategy
from memory_on_steroids.models.memory import Memory


class HybridStrategy(LifecycleStrategy):
    """Calculate lifecycle priority using temporal and usage signals."""

    CREATION_AGE_MULTIPLIER = 0.4
    LAST_ACCESS_MULTIPLIER = 0.6

    CREATION_WEIGHT = 0.4
    LAST_ACCESS_WEIGHT = 0.6

    IMPORTANCE_WEIGHT = 0.6
    ACCESS_WEIGHT = 0.4

    MAX_PROTECTION = 0.8
    ACCESS_SATURATION = 5

    def score(
            self,
            memory: Memory,
            *,
            now: datetime,
            decay_rate: float
    ) -> float:
           
        """Calculate memory lifecycle priority using a combination of
        creation age, last-access age, importance, and access frequency.

        Temporal signals determine how a memory's priority decays over time,
        while importance and normalized access frequency provide bounded
        retention protection.

        The final score is normalized between 0.0 and 1.0, where a higher
        score indicates greater lifecycle priority.

        This strategy does not modify or delete memories.
        """

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")

        if isinstance(decay_rate, bool) or not isinstance(decay_rate, (int, float)):
            raise TypeError("decay_rate must be numeric")

        if not math.isfinite(decay_rate) or decay_rate < 0:
            raise ValueError("decay_rate must be finite and non-negative")

        creation_time = memory.created_at
        access_time = memory.last_accessed_at or creation_time

        if now < creation_time or now<access_time:
            raise ValueError("now cannot be earlier than memory timestamps")

        creation_age_days =(now-creation_time).total_seconds() / 86400

        access_age_days = (now-access_time).total_seconds() / 86400

        creation_score = math.exp(
            -decay_rate*self.CREATION_AGE_MULTIPLIER*creation_age_days
        )

        access_score = math.exp(
            -decay_rate*self.LAST_ACCESS_MULTIPLIER*access_age_days
        )

        temporal_score =(
            self.CREATION_WEIGHT*creation_score + self.LAST_ACCESS_WEIGHT*access_score
        )

        normalized_access = (
            memory.access_count / (memory.access_count + self.ACCESS_SATURATION)
        )

        protection = self.MAX_PROTECTION*(self.IMPORTANCE_WEIGHT * memory.importance + self.ACCESS_WEIGHT*normalized_access)

        return temporal_score + (1-temporal_score)*protection
