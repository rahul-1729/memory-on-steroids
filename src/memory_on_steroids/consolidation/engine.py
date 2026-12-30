from time import perf_counter

from memory_on_steroids.consolidation.base import ConsolidationProvider
from memory_on_steroids.consolidation.batch import ConsolidationBatchResult
from memory_on_steroids.consolidation.candidate_selector import CandidateSelector
from memory_on_steroids.consolidation.grouping import MemoryGrouper
from memory_on_steroids.models import MemoryQuery
from memory_on_steroids.models.consolidation import ConsolidationResult
from memory_on_steroids.observability.emitter import EventEmitter
from memory_on_steroids.observability.models import ObservabilityEvent


class ConsolidationEngine:
    def __init__(
            self,
            candidate_selector: CandidateSelector,
            memory_grouper: MemoryGrouper,
            consolidation_provider: ConsolidationProvider,
            event_emitter: EventEmitter | None = None
    ) -> None:
        if event_emitter is not None and not isinstance(event_emitter, EventEmitter):
            raise TypeError("event_emitter must be an EventEmitter")

        self.event_emitter = event_emitter
        self.candidate_selector = candidate_selector
        self.memory_grouper = memory_grouper
        self.consolidation_provider = consolidation_provider

    def _emit_completed(
        self,
        start_time: float,
        candidate_count: int,
        group_count: int,
        ungrouped_count: int,
        result_count: int,
    ) -> None:
        if self.event_emitter is None:
            return

        self.event_emitter.emit(
            ObservabilityEvent(
                name="consolidation.completed",
                component="consolidation",
                metadata={
                    "candidate_count": candidate_count,
                    "group_count": group_count,
                    "ungrouped_count": ungrouped_count,
                    "result_count": result_count,
                    "duration_ms": (perf_counter() - start_time) * 1000,
                },
            )
        )

    def _emit_failed(
        self,
        start_time: float,
        error: Exception,
    ) -> None:
        if self.event_emitter is None:
            return

        self.event_emitter.emit(
            ObservabilityEvent(
                name="consolidation.failed",
                component="consolidation",
                metadata={
                    "error_type": type(error).__name__,
                    "duration_ms": (perf_counter() - start_time) * 1000,
                },
            )
        )

    def consolidate(
            self,
            query: MemoryQuery | None = None,
    ) -> ConsolidationBatchResult:
        """This method converts multiple episodic memories and turn them into more useful, structured knowledge while preserving the original memories and their provenance."""

        start_time = perf_counter()
        try:

            if self.event_emitter is not None:
                self.event_emitter.emit(
                    ObservabilityEvent(
                        name="consolidation.started",
                        component="consolidation",
                        metadata={},
                    )
                )

            candidates = self.candidate_selector.select(query)

            if self.event_emitter is not None:
                self.event_emitter.emit(
                    ObservabilityEvent(
                        name="consolidation.candidates_selected",
                        component="consolidation",
                        metadata={
                            "candidate_count": len(candidates),
                        },
                    )
                )

            if not candidates:
                self._emit_completed(
                    start_time=start_time,
                    candidate_count=0,
                    group_count=0,
                    ungrouped_count=0,
                    result_count=0,
                )
                return ConsolidationBatchResult(results=[],ungrouped_memory_ids=[])

            grouping_results = self.memory_grouper.group(candidates)

            if self.event_emitter is not None:
                self.event_emitter.emit(
                    ObservabilityEvent(
                        name="consolidation.grouping_completed",
                        component="consolidation",
                        metadata={
                            "group_count": len(grouping_results.groups),
                            "ungrouped_count": len(
                                grouping_results.ungrouped_memory_ids
                            ),
                        },
                    )
                )

            grouped_ids:list=[
                memory_id
                for group in grouping_results.groups
                for memory_id in group
            ]
            ungrouped_ids:list=grouping_results.ungrouped_memory_ids
            candidate_ids:set= {memory.id for memory in candidates}

            all_returned_ids=grouped_ids+ungrouped_ids
            unique_returned_ids = set(all_returned_ids)

            if len(all_returned_ids)!=len(unique_returned_ids):

                duplicate_ids = {
                memory_id
                for memory_id in all_returned_ids
                if all_returned_ids.count(memory_id) > 1
                }

                raise ValueError(
                "MemoryGrouper returned duplicate memory IDs. "
                f"Duplicate IDs: {sorted(duplicate_ids)}. "
                "Ensure each candidate memory appears exactly once, "
                "either in a group or in ungrouped_memory_ids."
                )

            missing_ids = candidate_ids - unique_returned_ids
            if missing_ids:
                raise ValueError(
                "MemoryGrouper failed to account for all selected candidates. "
                f"Missing IDs: {sorted(missing_ids)}. "
                "Ensure every candidate appears in a group or in ungrouped_memory_ids."
                )

            unexpected_ids = unique_returned_ids - candidate_ids
            if unexpected_ids:
                raise ValueError(f"Unexpected IDs: {sorted(unexpected_ids)}")

            memory_map = {
                memory.id: memory
                for memory in candidates
            }

            group_memories = [
            [memory_map[memory_id] for memory_id in group]
            for group in grouping_results.groups
            ]

            results =[] 

            for group in group_memories:
                result = self.consolidation_provider.consolidate(group)

                expected_ids = {memory.id for memory in group}
                
                
                if not isinstance(result,ConsolidationResult):
                    raise TypeError(  "ConsolidationProvider.consolidate() must return a "
                    f"ConsolidationResult, but received {type(result).__name__}. "
                    "Check your custom provider's consolidate() implementation.")
                
                actual_ids = set(result.source_memory_ids)

                if expected_ids != actual_ids:
                    missing_ids = expected_ids - actual_ids
                    unexpected_ids = actual_ids - expected_ids

                    raise ValueError(
                        "ConsolidationProvider returned incorrect source_memory_ids. "
                        f"Missing IDs: {sorted(missing_ids)}. "
                        f"Unexpected IDs: {sorted(unexpected_ids)}. "
                        "Ensure the provider returns exactly the IDs of the "
                        "memories passed to consolidate()."
                    )

                results.append(result)

            self._emit_completed(
                start_time=start_time,
                candidate_count=len(candidates),
                group_count=len(grouping_results.groups),
                ungrouped_count=len(grouping_results.ungrouped_memory_ids),
                result_count=len(results),
            )

            return ConsolidationBatchResult(results=results, ungrouped_memory_ids=grouping_results.ungrouped_memory_ids)

        except Exception as error:
            self._emit_failed(start_time, error)
            raise