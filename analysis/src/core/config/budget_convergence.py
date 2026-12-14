from typing import Self

import numpy as np
from pydantic import Field, model_validator

from .base import (
    BaseExperimentConfig,
    OptimizerName,
    OptionalDict,
    StrictModel,
)


class BudgetProblemSpec(StrictModel):
    name: str
    min_solutions: int = Field(default=10, ge=4)
    max_solutions: int = Field(default=24, ge=4)
    min_evaluations: int = Field(default=200, ge=1)
    max_evaluations: int = Field(default=480, ge=1)
    n_points: int = Field(default=8, ge=1)
    params: OptionalDict = Field(default_factory=dict)

    @model_validator(mode='after')
    def _validate_ranges(self) -> Self:
        if self.max_solutions < self.min_solutions:
            raise ValueError('max_solutions must be >= min_solutions')
        if self.max_evaluations < self.min_evaluations:
            raise ValueError('max_evaluations must be >= min_evaluations')
        return self

    def build_budgets(self) -> list[tuple[int, int]]:
        raw_sols = np.linspace(self.min_solutions, self.max_solutions, self.n_points)
        raw_evals = np.linspace(
            self.min_evaluations, self.max_evaluations, self.n_points
        )
        sols = [round(s) for s in raw_sols]
        evals = [round(e) for e in raw_evals]
        return list(zip(sols, evals, strict=True))


class BudgetConvergenceConfig(BaseExperimentConfig):
    problems: list[BudgetProblemSpec] = Field(min_length=1)
    optimizers: dict[OptimizerName, OptionalDict] = Field(min_length=1)
