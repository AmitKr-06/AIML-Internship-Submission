from pydantic import BaseModel, Field


class CampaignOptimizationRequest(BaseModel):
    """
    Request schema for campaign budget optimization.
    """
    budget: float = Field(gt=0, description="Available campaign budget in INR", examples=[10000])
