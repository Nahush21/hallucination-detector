"""Common example format shared by every dataset converter and scorer."""
from dataclasses import dataclass

SUPPORTED = 1
UNSUPPORTED = 0


@dataclass(frozen=True)
class Example:
    document: str
    claim: str
    label: int  # 1 = supported, 0 = unsupported (hallucinated)
    source: str  # sub-dataset name, used for per-dataset metrics

    def __post_init__(self):
        if self.label not in (SUPPORTED, UNSUPPORTED):
            raise ValueError(f"label must be 0 or 1, got {self.label!r}")
        if not self.document or not self.claim:
            raise ValueError("document and claim must be non-empty")
