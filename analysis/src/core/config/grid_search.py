from typing import Self

import numpy as np
from pydantic import Field, model_validator

from .base import (
    BaseExperimentConfig,
    OptimizerName,
    OptionalDict,
    ProblemSpec,
    StrictModel,
)


class AxisSpec(StrictModel):
    param: str
    values: list[float | int] | None = None
    center: float | None = None
    points: int = Field(default=5, ge=1)

    @model_validator(mode='after')
    def _validate_mode(self) -> Self:
        if (self.values is None) == (self.center is None):
            raise ValueError('Axis must specify exactly one of "values" or "center"')
        if self.values is not None and not self.values:
            raise ValueError('"values" cannot be empty')
        return self

    def resolve_values(self) -> list[float | int]:
        if self.values is not None:
            return list(self.values)
        assert self.center is not None
        if self.points <= 1:
            return [self.center]
        return [float(self.center * m) for m in np.geomspace(0.5, 2.0, self.points)]


class OptimizerGridSpec(StrictModel):
    x: AxisSpec
    y: AxisSpec | None = None
    z: AxisSpec | None = None
    params: OptionalDict = Field(default_factory=dict)

    @model_validator(mode='after')
    def _validate_axes(self) -> Self:
        if self.z is not None and self.y is None:
            raise ValueError('Axis "z" cannot be defined without "y"')
        return self

    @property
    def axes(self) -> list[AxisSpec]:
        return [a for a in (self.x, self.y, self.z) if a is not None]

    @property
    def active_params(self) -> list[str]:
        return [a.param for a in self.axes]


class GridProblemSpec(ProblemSpec):
    vmin: float | None = None
    vmax: float | None = None


class GridSearchConfig(BaseExperimentConfig):
    vmin: float | None = None
    vmax: float | None = None
    problems: list[GridProblemSpec] = Field(min_length=1)
    optimizers: dict[OptimizerName, OptimizerGridSpec] = Field(min_length=1)
