import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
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


DEFAULT_ADAPTIVE_WEIGHTS={
            "creation_age":-0.4,
            "last_access_age": -0.6,
            "importance":0.6,
            "access_frequency":0.4
        }

@dataclass
class AdaptiveModel:
    
    weights: dict[str,float] = field(
        default_factory=lambda: DEFAULT_ADAPTIVE_WEIGHTS.copy()
    )

    bias: float=0.0
    sample_count:int=0
    version:int=1
    updated_at: datetime=field(default_factory=lambda:datetime.now(UTC))


    def __post_init__(self):
        expected_features = set(DEFAULT_ADAPTIVE_WEIGHTS)

        if not isinstance(self.weights,dict):
            raise TypeError("weights must be a dictionary")

        if set(self.weights)!=expected_features:
            raise ValueError("weights must contain exactly the expected features")

        for name, weight in self.weights.items():
            if isinstance(weight,bool) or not isinstance(weight,(int,float)):
                raise TypeError(f"weight for {name} must be a numeric")

            if not math.isfinite(weight):
                raise ValueError(f"weight for {name} must be finite")

        if isinstance(self.bias, bool) or not isinstance(self.bias, (int,float)):
            raise TypeError("bias must be numeric")

        if not math.isfinite(self.bias):
            raise ValueError("bias must be finite")

        if isinstance(self.sample_count, bool) or not isinstance(self.sample_count,int):
            raise TypeError("sample_count must be an integer")
        if self.sample_count<0:
            raise ValueError("sample_count cannot be negative")

        if isinstance(self.version, bool) or not isinstance(self.version,int):
            raise TypeError("version must be an integer")

        if self.version < 1:
            raise ValueError("version must be positive")

        if not isinstance(self.updated_at,datetime):
            raise TypeError('updated_at must be a datetime')

        if self.updated_at.tzinfo is None or self.updated_at.utcoffset() is None:
            raise ValueError("updated_at must be timezone-aware")
    