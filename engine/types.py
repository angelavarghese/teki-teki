from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ReviewFlag:
    pattern_id: str
    risk_category: str
    entity_scope: str
    entity_id: str
    period: str
    support: int
    metric: str
    observed: float | None
    expected: float | None
    effect: float | None
    detector: str
    evidence: dict[str, Any] = field(default_factory=dict)
    model_version: str = "0.1.0"
    thresholds: dict[str, Any] = field(default_factory=dict)
    p_value: float | None = None
    q_value: float | None = None
    exposure: float | None = None
    guardrail_status: str = "passed"
    disposition: str = "review"

    @property
    def flag_id(self) -> str:
        identity_parts = [
            self.pattern_id,
            self.entity_scope,
            self.entity_id,
            self.period,
            self.metric,
        ]
        identity_parts.extend(
            f"{dimension}={self.evidence[dimension]!r}"
            for dimension in ("product", "segment")
            if dimension in self.evidence
        )
        identity = "\x1f".join(identity_parts)
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        return f"flag_{digest}"

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["flag_id"] = self.flag_id
        return result
