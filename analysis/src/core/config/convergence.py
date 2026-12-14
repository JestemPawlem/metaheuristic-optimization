from pydantic import Field

from .base import (
    BaseExperimentConfig,
    OptimizerName,
    OptionalDict,
    ProblemSpec,
)


class ConvergenceConfig(BaseExperimentConfig):
    problems: list[ProblemSpec] = Field(min_length=1)
    optimizers: dict[OptimizerName, OptionalDict] = Field(min_length=1)
