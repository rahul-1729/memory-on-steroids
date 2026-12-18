import math
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from memory_on_steroids.types.feedback_source import FeedbackSource


@dataclass
class AdaptiveFeedback:
    memory_id: UUID
    usefulness: float
    confidence: float
    source: FeedbackSource
    created_at: datetime
    retrieval_id: UUID | None = None

    def __post_init__(self):
        if not isinstance(self.memory_id,UUID):
            raise TypeError("memory_id must be a UUID")
        
        if isinstance(self.usefulness,bool) or not isinstance (self.usefulness,(int,float)):
            raise TypeError("usefulness must be numeric")
        if not math.isfinite(self.usefulness):
            raise ValueError("usefulness must be finite")
        if not 0.0<=self.usefulness<=1.0:
            raise ValueError("usefulness must be between 0.0 and 1.0")

        if isinstance(self.confidence,bool) or not isinstance (self.confidence,(int,float)):
            raise TypeError("confidence must be numeric")
        if not math.isfinite(self.confidence):
            raise ValueError("confidence must be finite")
        if not 0.0<=self.confidence<=1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")

        
        if not isinstance(self.source, FeedbackSource):
            raise TypeError("source must be a valid FeedbackSource")

        if self.retrieval_id is not None and not isinstance(self.retrieval_id,UUID):
            raise TypeError("retrieval_id must be a UUID or None")

        if not isinstance(self.created_at,datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")