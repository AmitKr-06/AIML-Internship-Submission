# Final business recommendations (Notebook 05)

> All results come from a synthetic simulation with illustrative offer costs and CLV. They validate the analytical workflow; they are NOT real-world causal evidence.

## 1. Which customers should the company target?
- At a budget of Rs 100,000 the optimizer selects 680 of 2113 held-out customers (32%).
- Selected customers: mean CLV Rs 31,162 (others Rs 22,465); fiber without tech support 83% (others 7%); month-to-month 87% (others 40%); mean churn score 0.51 (others 0.15).
- Among the selected customers the offer saves about 33% and pushes away about 1.6% (simulation truth); the rest behave the same with or without it.
- Exclude contract-locked (two-year) customers and anyone whose shrunk estimated net value is not positive. The profile above is a screening guide; the actual list should come from the uplift model.

## 2. Which offers are most valuable?
Fiber customers without tech support (pilot, observed estimate):
- 10% discount: estimated profit per customer Rs 740 (95% CI -1,610 to 3,089), ROI 7.4x -> not distinguishable from zero
- 20% discount: estimated profit per customer Rs 3,908 (95% CI 1,614 to 6,202), ROI 19.5x -> confirmed positive
- service upgrade: estimated profit per customer Rs 8,708 (95% CI 6,534 to 10,881), ROI 58.1x -> confirmed positive
Everyone else:
- 10% discount: estimated profit per customer Rs 874 (95% CI -490 to 2,237), ROI 8.7x -> not distinguishable from zero
- 20% discount: estimated profit per customer Rs 837 (95% CI -529 to 2,203), ROI 4.2x -> not distinguishable from zero
- service upgrade: estimated profit per customer Rs -43 (95% CI -1,403 to 1,317), ROI -0.3x -> not distinguishable from zero
Does the effect really differ between the two groups? (exploratory subgroup test, Holm-corrected)
- 10% discount: lift +3.3 points (fiber, no tech support) vs +1.0 points (others); difference +2.3 points, Holm p = 0.4925
- 20% discount: lift +12.9 points (fiber, no tech support) vs +0.6 points (others); difference +12.2 points, Holm p = 0.0005
- service upgrade: lift +30.6 points (fiber, no tech support) vs -0.0 points (others); difference +30.6 points, Holm p = 0.0000
- The service upgrade is the most valuable offer where it works; the 20% discount helps only the responsive group; the 10% discount is not confirmed anywhere. Relative lift can mislead when baseline retention is low, so decisions use absolute lift and profit.

## 3. Which targeting strategy performs best?
- Mean estimated incremental profit over 500 repeated experiments at Rs 30,000 (sd across repeats): Random Rs 565,295 (424,854); Churn-only Rs 647,380 (226,086); Uplift-based Rs 2,014,023 (319,781); Optimized (PuLP) Rs 2,212,580 (396,503); Churn ranking + best offer (extra) Rs 1,844,552 (245,483).
- Realized profit of the same lists (simulation truth): Random Rs 567,392; Churn-only Rs 649,520; Uplift-based Rs 1,991,363; Optimized (PuLP) Rs 2,200,409; Churn ranking + best offer (extra) Rs 1,847,186.
- Share of repeated experiments in which one A/B test would show PuLP ahead (true difference in brackets): Random 100% (Rs 1,633,017); Churn-only 100% (Rs 1,550,889); Uplift-based 62% (Rs 209,046); Churn ranking + best offer (extra) 77% (Rs 353,223).
- Detection power at this budget (share of repeats with p < 0.05): Random 19%; Churn-only 68%; Uplift-based 100%; Optimized (PuLP) 100%; Churn ranking + best offer (extra) 100%.
- A single experiment can mis-rank strategies whose profits are close, so rank by repeated experiments or confidence intervals, not by one draw. Uplift-based and churn-ranking-plus-best-offer lists are close to PuLP; random and churn-only (always the 20% discount) are far behind.

## 4. How much budget should be allocated?
- Under the illustrative rule 'an extra rupee must return at least Rs 20 of estimated net value', the recommended budget is about Rs 100,000.
- The recommendation depends on the hurdle: Rs 10 per rupee -> Rs 150,000 (46% of customers); Rs 20 per rupee -> Rs 100,000 (32% of customers); Rs 30 per rupee -> Rs 100,000 (32% of customers); Rs 40 per rupee -> Rs 75,000 (24% of customers); Rs 50 per rupee -> Rs 50,000 (16% of customers).
- This budget is for the 2113 held-out customers (about Rs 47 per customer); scale it in proportion for a different customer base.
- The budget stops binding at about Rs 184,450 (every positive-value customer is already covered); returns flatten well before that.
- A/B check of the recommended plan: lift +0.294 (95% CI +0.226 to +0.362); estimated profit Rs 5,646,873 (95% CI 3,947,585 to 7,375,522).

## 5. Limitations
- Synthetic data and one simulated draw; costs and CLV are illustrative; discount cost is a fixed per-contact amount, and revenue is measured over the CLV horizon (12 to 30 months), not per year.
- The upgrade dominating the discounts is a simulator-design effect, not a finding about real customers; the fiber/no-tech-support subgroup was chosen with knowledge of the simulator and is exploratory.
- Business impact is extrapolated from a 50/50 holdout to the full targeted list; uplift estimates carry a winner's-curse risk (shrinkage and margin were applied in Notebook 04).
- Small strategy experiments are imbalanced by chance (max |SMD| 0.40 in lists of 50 to 200 customers); single-experiment rankings are noisy.
- Retention is a single binary outcome; no capacity limits, seasonality, spillovers or long-run effects.

## 6. What to test in a real campaign
- A randomized holdout inside the targeted list, stratified by predicted-uplift decile and key covariates (or analysed with covariate adjustment), with sample size set from a power calculation like Cell 11.
- Pre-registered primary metric (retention at a fixed horizon) and incremental margin per customer; guardrails for complaints and customers pushed away.
- Offer-specific arms with multiple-comparison correction and a pre-specified heterogeneity analysis; compare uplift-based and churn-based targeting head to head.
- Replace illustrative costs and CLV with measured values; check uplift calibration by decile; roll out in stages.