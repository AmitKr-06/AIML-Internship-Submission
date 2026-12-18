from fastapi import APIRouter, HTTPException, Query

from backend.app.services.customer_service import (
    get_customers,
    get_customer_by_id,
)


router = APIRouter(
    prefix="/customers",
    tags=["Customer Management"],
)


@router.get("")
def customers_endpoint(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None, max_length=100),
    churned: bool | None = Query(default=None),
    contract: str | None = Query(default=None),
    internet_service: str | None = Query(default=None),
):
    """
    Retrieve customers with search, filtering and pagination.
    """

    try:
        result = get_customers(
            limit=limit,
            offset=offset,
            search=search,
            churned=churned,
            contract=contract,
            internet_service=internet_service,
        )

        return {
            "status": "success",
            "message": "Customers retrieved successfully",
            "total_customers": result["total"],
            "limit": result["limit"],
            "offset": result["offset"],
            "data": result["data"],
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve customers: {str(error)}",
        )


@router.get("/{customer_id}")
def customer_detail_endpoint(customer_id: str):
    """
    Retrieve one customer's profile, latest prediction
    and campaign history.
    """

    try:
        customer = get_customer_by_id(customer_id)

        if customer is None:
            raise HTTPException(
                status_code=404,
                detail=f"Customer {customer_id} not found",
            )

        return {
            "status": "success",
            "message": "Customer details retrieved successfully",
            "data": customer,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve customer details: {str(error)}",
        )
