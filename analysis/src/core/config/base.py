from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
)

from src.core.common import OPTIMIZERS


def _validate_optimizer_name(name: str) -> str:
    if name not in OPTIMIZERS:
        raise ValueError(f'Unknown optimizer "{name}". Allowed: {OPTIMIZERS}')
    return name


OptimizerName = Annotated[str, AfterValidator(_validate_optimizer_name)]
OptionalDict = Annotated[
    dict[str, Any], BeforeValidator(lambda v: {} if v is None else v)
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


class BaseExperimentConfig(StrictModel):
    seed: int = 0
    n_runs: int = Field(default=10, ge=1)


class ProblemSpec(StrictModel):
    name: str
    n_solutions: int = Field(default=20, ge=1)
    max_evaluations: int = Field(default=400, ge=1)
    params: OptionalDict = Field(default_factory=dict)


def load_config[T: BaseModel](path: Path, schema: type[T]) -> T:
    if not path.is_file():
        raise FileNotFoundError(f'Config file not found: {path}')
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    return schema.model_validate(raw)
