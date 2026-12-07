"""Language model router that maps each RAG task to either the SLM or the LLM client."""

from typing import Literal

from core.tasks import RAGTask
from core.router.features import (
    TFeatureVector, 
    RAGFeatureExtractor
)
from core.router.policies import Routable

TRoutingMode = Literal["slm", "llm", "dynamic"]


class LMRouter:
    """Routes a ``RAGTask`` to either the small or large language model based on the active mode.

    Supported modes:
        - ``"slm"`` / ``"llm"``: static routing, always selects the respective model.
        - ``"dynamic"``: delegates to the per-task ``Routable`` policy. The policy receives the feature
          vector or the raw ``RAGTask``, depending on its ``INPUT`` attribute (default ``"features"``), so new
          policies plug in without changing the router.

    Args:
        mode: Routing strategy from ``TRoutingMode``.
        routing_policies: Per-task policy objects; required for dynamic modes.
        feature_extractor: Extracts the feature vector used by rule-based policies.
    """

    def __init__(
            self,
            mode: TRoutingMode,
            routing_policies: dict[str, Routable],
            feature_extractor: RAGFeatureExtractor,
        ) -> None:
        self.mode = mode
        self.routing_policies = routing_policies
        self.feature_extractor = feature_extractor

    async def select_language_model(self, task_instance: RAGTask) -> tuple[TFeatureVector, str]:
        """Compute the feature vector for ``task_instance`` and return ``(fvector, route)``.

        Args:
            task_instance: The RAG task to route.

        Returns:
            A tuple of the extracted feature vector and the routing decision (``"_slm"`` or ``"_llm"``).

        Raises:
            ValueError: If ``self.mode`` is not a recognised routing mode.
        """
        fvector = self.feature_extractor.extract_from_task(task_instance)

        match self.mode:

            case "slm":
                selection = "_slm"

            case "llm":
                selection = "_llm"

            case "dynamic":
                policy = self.routing_policies[task_instance.name]

                # Any ``Routable`` works: the policy's ``INPUT`` attribute says what it consumes.
                policy_input = getattr(policy, "INPUT", "features")

                match policy_input:
                    case "features":
                        use_large_model_decision = await policy.call_large_model(fvector)
                    case "task":
                        use_large_model_decision = await policy.call_large_model(task_instance)
                    case _:
                        raise ValueError(
                            f"Unsupported policy input {policy_input!r} for policy {type(policy).__name__}"
                        )

                selection = "_llm" if use_large_model_decision else "_slm"

            case _:
                raise ValueError("Unsupported routing mode received: %s", self.mode)
        return fvector, selection
