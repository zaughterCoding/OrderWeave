"""Model selection for non-authorizing retail stages."""
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Optional

from monitor import live_events

ROUTABLE_AUX_STAGES = frozenset({"plan", "intent", "compact", "composer"})


@dataclass(frozen=True)
class StageModelRouting:
    primary_model: str
    stage_models: Mapping[str, str] = field(default_factory=dict)
    fallback_to_primary: bool = True

    def __post_init__(self):
        overrides = dict(self.stage_models)
        forbidden = overrides.keys() - ROUTABLE_AUX_STAGES
        if forbidden or not self.primary_model or not all(overrides.values()):
            raise ValueError(f"Invalid stage routing: {sorted(forbidden)}")
        object.__setattr__(self, "stage_models", MappingProxyType(overrides))

    def model_for(self, stage: str) -> str:
        return self.stage_models.get(stage, self.primary_model)

    def fallback_for(self, stage: str) -> Optional[str]:
        if self.fallback_to_primary and self.model_for(stage) != self.primary_model:
            return self.primary_model
        return None


def record_fallback(stage, from_model, to_model, reason):
    event = dict(stage=stage, from_model=from_model, to_model=to_model,
                 reason=reason, fallback_triggered=True)
    live_events.emit("routing", "fallback", **event)
    return event
