from fastapi import APIRouter, HTTPException, Query
from backend.app.schemas.campaign import CampaignOptimizationRequest
from backend.app.services.campaign_service import optimize_campaign
from backend.app.services.campaign_results_service import get_campaign_results


router = APIRouter(prefix="/campaign", tags=["Campaign Management"])


@router.post("/optimize")
def optimize_campaign_endpoint(request: CampaignOptimizationRequest):
    """
    Optimize customer-offer assignments using a campaign budget.
    """

    try:
        result = optimize_campaign(budget=request.budget)

        return {
            "status": "success",
            "message": "Campaign optimization completed successfully",
            "data": result
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Campaign optimization failed: {str(error)}")


@router.get("/results")
def campaign_results_endpoint(campaign_id: int | None = Query(default=None, ge=1)):
    """
    Retrieve stored campaign performance results.
    """

    try:
        results = get_campaign_results(campaign_id=campaign_id)

        if campaign_id is not None and not results:
            raise HTTPException(status_code=404, detail=f"Campaign {campaign_id} not found")

        return {
            "status": "success",
            "message": "Campaign results retrieved successfully",
            "total_campaigns": len(results),
            "data": results
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve campaign results: {str(error)}")
