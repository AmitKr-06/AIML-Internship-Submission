from src.components.offer_optimizer import OfferOptimizer


def optimize_campaign(budget: float) -> dict:
    """
    Optimize customer-offer assignments for a requested budget.

    Reuses the existing OfferOptimizer implementation.
    Does not save or overwrite notebook artifacts.
    """
    optimizer = OfferOptimizer()
    # Step 1: Load held-out customers and their existing scores
    customers = optimizer.load_customers()

    # Step 2: Build the customer-offer optimization matrix
    matrix = optimizer.build_matrix(customers)

    # Step 3: Run optimization for the requested budget
    assignments, status, objective = optimizer.optimize(M=matrix, budget=budget)

    # Step 4: Validate the generated allocation
    validation = optimizer.validate(A=assignments, budget=budget, status=status, objective=objective)

    # Step 5: Calculate campaign performance
    results = optimizer.evaluate(A=assignments, budget=budget, status=status)

    # Step 6: Prepare customer-offer assignment records
    cfg = optimizer.config

    output_columns = ["cust_id", cfg.id_col, "split", "offer", "cost",
        "uplift", "clv", "exp_value", "net_value", "churn_score"]

    output = assignments[output_columns].copy()

    output["offer_name"] = output["offer"].map(cfg.offer_name)

    # Convert NumPy scalar values into standard Python values
    records = []

    for record in output.to_dict(orient="records"):
        clean_record = {key: value.item() if hasattr(value, "item") else value
            for key, value in record.items()
        }
        records.append(clean_record)

    return {
        "budget": float(budget),
        "results": results,
        "validation": validation,
        "assignments": records
    }
