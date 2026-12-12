import math
from datetime import datetime

from memory_on_steroids.lifecycle.base import LifecycleStrategy
from memory_on_steroids.models.memory import Memory


class ExponentialStrategy(LifecycleStrategy):
    def score(self, memory: Memory, *, now: datetime, decay_rate: float)-> float:
        """The rate is measured in per day and the final output is in between 0 to 1"""

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")

        if isinstance(decay_rate, bool) or not isinstance(decay_rate, (int,float)):
            raise TypeError("decay_rate must be numeric")

        if not math.isfinite(decay_rate) or decay_rate < 0:
            raise ValueError("decay_rate must be finite and non-negative")

        reference_time = memory.last_accessed_at or memory.created_at

        if now < reference_time:
            raise ValueError("now cannot be earlier than the reference timestamp")

        elapsed_time = now-reference_time
        elapsed_days = elapsed_time.total_seconds()/86400

        return math.exp(-decay_rate*elapsed_days)
