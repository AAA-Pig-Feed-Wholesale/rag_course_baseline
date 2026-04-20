from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class GenerationOutput:
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, prompt: str, system_prompt: str | None = None) -> GenerationOutput:
        raise NotImplementedError

