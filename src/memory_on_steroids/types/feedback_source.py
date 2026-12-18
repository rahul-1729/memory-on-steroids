from enum import StrEnum


class FeedbackSource(StrEnum):
    EXPLICIT_USER ="explicit_user"
    HUMAN_EVALUATION="human_evaluation"
    AGENT_OUTCOME="agent_outcome"
    TASK_OUTCOME="task_outcome"