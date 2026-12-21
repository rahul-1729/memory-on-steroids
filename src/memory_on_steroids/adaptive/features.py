import math
from datetime import datetime

from memory_on_steroids.models import Memory


class AdaptiveFeatureExtractor:
    """Extract normalized lifecycle features from a memory."""

    ACCESS_SATURATION = 5

    def extract(
            self,
            memory: Memory,
            *,
            now: datetime,
            decay_rate: float,
    ) -> dict[str, float]:

        if not isinstance(memory, Memory):
            raise TypeError("memory must be a Memory instance")

        if not isinstance(now, datetime):
            raise TypeError("now must be a datetime")

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")

        if isinstance(decay_rate, bool) or not isinstance(decay_rate, (int,float)):
            raise TypeError("decay_rate must be numeric")

        if not math.isfinite(decay_rate) or decay_rate < 0:
            raise ValueError("decay_rate must be finite and non-negative")

        if now < memory.created_at:
            raise ValueError("now cannot be earlier than memory creation time")

        last_accessed_at = memory.last_accessed_at or memory.created_at

        if now < last_accessed_at:
            raise ValueError("now cannot be earlier than last access time")

        creation_age_days = (
            now - memory.created_at
        ).total_seconds() / 86400

        last_access_age_days = (
            now - last_accessed_at
        ).total_seconds() / 86400

        creation_age = 1 - math.exp(
            -decay_rate * creation_age_days
        )

        last_access_age = 1-math.exp(
            -decay_rate * last_access_age_days
        )

        access_frequency = (
            memory.access_count / (memory.access_count + self.ACCESS_SATURATION)
        )

        return {
            "creation_age": creation_age,
            "last_access_age": last_access_age,
            "importance": float(memory.importance),
            "access_frequency": access_frequency
        }