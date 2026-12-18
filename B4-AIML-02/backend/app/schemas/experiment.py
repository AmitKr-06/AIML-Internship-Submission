from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExperimentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment_name: str = Field(min_length=3, max_length=200, description="Unique name for the experiment")
    experiment_type: Literal["pilot_multi_arm", "strategy_ab"]
    campaign_id: int | None = Field(default=None, ge=1)
    is_synthetic: bool = Field(default=True, description="Whether this experiment uses synthetic data")
    strategy: str | None = Field(default=None, max_length=150)
    budget_inr: float | None = Field(default=None, gt=0)
    treatment_share: float | None = Field(default=None, gt=0, lt=1)
    randomization_seed: int | None = Field(default=42)
    design_description: str | None = None
    config: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_experiment_definition(self):
        if self.experiment_type == "strategy_ab":
            if not self.strategy:
                raise ValueError("strategy is required for strategy_ab experiments.")

            if self.budget_inr is None:
                raise ValueError("budget_inr is required for strategy_ab experiments.")

        if self.experiment_type == "pilot_multi_arm":
            if self.strategy is not None or self.budget_inr is not None:
                raise ValueError("strategy and budget_inr should not be provided "
                    "for pilot_multi_arm experiments."
                )

        return self
