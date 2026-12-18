
import { useState } from "react";
import {
  BrainCircuit,
  TrendingUp,
  AlertCircle,
  CheckCircle2,
  RotateCcw,
  Sparkles,
} from "lucide-react";

import { predictUplift } from "../services/api";
import "../styles/uplift.css";

const initialForm = {
  customer_id: "",
  tenure: "12",
  MonthlyCharges: "70",
  TotalCharges: "840",
  SeniorCitizen: "No",
  Partner: "No",
  Dependents: "No",
  MultipleLines: "No",
  InternetService: "Fiber optic",
  OnlineSecurity: "No",
  OnlineBackup: "No",
  DeviceProtection: "No",
  TechSupport: "No",
  StreamingTV: "No",
  StreamingMovies: "No",
  Contract: "Month-to-month",
  PaperlessBilling: "Yes",
  PaymentMethod: "Electronic check",
};

const fieldSections = [
  {
    title: "Customer Information",
    fields: [
      { name: "customer_id", label: "Customer ID", type: "text", optional: true },
      { name: "tenure", label: "Tenure (months)", type: "number", min: 0, max: 100 },
      { name: "MonthlyCharges", label: "Monthly Charges (₹)", type: "number", min: 0, max: 200, step: "0.01" },
      { name: "TotalCharges", label: "Total Charges (₹)", type: "number", min: 0, max: 20000, step: "0.01" },
    ],
  },
  {
    title: "Customer Profile",
    fields: [
      { name: "SeniorCitizen", label: "Senior Citizen", options: ["No", "Yes"] },
      { name: "Partner", label: "Has Partner", options: ["No", "Yes"] },
      { name: "Dependents", label: "Has Dependents", options: ["No", "Yes"] },
      { name: "PaperlessBilling", label: "Paperless Billing", options: ["No", "Yes"] },
    ],
  },
  {
    title: "Services",
    fields: [
      { name: "MultipleLines", label: "Multiple Lines", options: ["No", "Yes", "No phone service"] },
      { name: "InternetService", label: "Internet Service", options: ["DSL", "Fiber optic", "No"] },
      { name: "OnlineSecurity", label: "Online Security", options: ["No", "Yes", "No internet service"] },
      { name: "OnlineBackup", label: "Online Backup", options: ["No", "Yes", "No internet service"] },
      { name: "DeviceProtection", label: "Device Protection", options: ["No", "Yes", "No internet service"] },
      { name: "TechSupport", label: "Tech Support", options: ["No", "Yes", "No internet service"] },
      { name: "StreamingTV", label: "Streaming TV", options: ["No", "Yes", "No internet service"] },
      { name: "StreamingMovies", label: "Streaming Movies", options: ["No", "Yes", "No internet service"] },
    ],
  },
  {
    title: "Contract & Payment",
    fields: [
      { name: "Contract", label: "Contract Type", options: ["Month-to-month", "One year", "Two year"] },
      {
        name: "PaymentMethod",
        label: "Payment Method",
        options: [
          "Electronic check",
          "Mailed check",
          "Bank transfer (automatic)",
          "Credit card (automatic)",
        ],
      },
    ],
  },
];

function formatOfferName(name) {
  return name
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

export default function UpliftPrediction() {
  const [form, setForm] = useState(initialForm);
  const [estimator, setEstimator] = useState("x_learner");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (event) => {
    const { name, value } = event.target;

    setForm((previous) => ({
      ...previous,
      [name]: value,
    }));

    setResult(null);
    setError("");
  };

  const handleReset = () => {
    setForm(initialForm);
    setEstimator("x_learner");
    setResult(null);
    setError("");
  };

  const handleSubmit = async (event) => {
    event.preventDefault();

    setLoading(true);
    setError("");
    setResult(null);

    const payload = {
      ...form,
      customer_id: form.customer_id.trim() || null,
      tenure: Number(form.tenure),
      MonthlyCharges: Number(form.MonthlyCharges),
      TotalCharges: Number(form.TotalCharges),
    };

    try {
      const response = await predictUplift(payload, estimator);

      if (response.status !== "success" || !response.data) {
        throw new Error("The API returned an unexpected response.");
      }

      setResult(response.data);
    } catch (err) {
      const detail = err.response?.data?.detail;

      setError(
        typeof detail === "string"
          ? detail
          : err.message || "Unable to generate uplift prediction."
      );
    } finally {
      setLoading(false);
    }
  };

  const upliftEntries = result
    ? Object.entries(result.uplift_by_offer || {})
    : [];

  return (
    <div className="page-container uplift-page">
      <div className="uplift-header">
        <div>
          <h1>Uplift Prediction</h1>
          <p>
            Estimate how different retention offers may influence
            customer retention.
          </p>
        </div>

        <div className="uplift-model-indicator">
          <BrainCircuit size={18} />
          <span>Uplift Models Connected</span>
        </div>
      </div>

      <div className="uplift-info">
        <Sparkles size={18} />
        <span>
          Uplift estimates the difference in predicted retention
          probability between receiving an offer and the control
          condition.
        </span>
      </div>

      <div className="uplift-layout">
        <form className="uplift-form" onSubmit={handleSubmit}>
          <div className="uplift-form-heading">
            <div>
              <h2>Customer Details</h2>
              <p>Enter the customer features for uplift estimation.</p>
            </div>
            <TrendingUp size={23} />
          </div>

          <section className="uplift-estimator">
            <label htmlFor="estimator">Uplift Estimator</label>
            <select
              id="estimator"
              value={estimator}
              onChange={(event) => {
                setEstimator(event.target.value);
                setResult(null);
                setError("");
              }}
            >
              <option value="x_learner">X-Learner</option>
              <option value="two_model_lr">Two-Model (Logistic Regression)</option>
            </select>
            <p>
              Select which trained model bundle should estimate
              the offer effects.
            </p>
          </section>

          {fieldSections.map((section) => (
            <section className="uplift-section" key={section.title}>
              <h3>{section.title}</h3>

              <div className="uplift-fields-grid">
                {section.fields.map((field) => (
                  <div className="uplift-field" key={field.name}>
                    <label htmlFor={`uplift-${field.name}`}>
                      {field.label}
                      {field.optional && (
                        <span className="uplift-optional">Optional</span>
                      )}
                    </label>

                    {field.options ? (
                      <select
                        id={`uplift-${field.name}`}
                        name={field.name}
                        value={form[field.name]}
                        onChange={handleChange}
                        required
                      >
                        {field.options.map((option) => (
                          <option key={option} value={option}>
                            {option}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        id={`uplift-${field.name}`}
                        name={field.name}
                        type={field.type}
                        value={form[field.name]}
                        onChange={handleChange}
                        min={field.min}
                        max={field.max}
                        step={field.step}
                        required={!field.optional}
                      />
                    )}
                  </div>
                ))}
              </div>
            </section>
          ))}

          {error && (
            <div className="uplift-error">
              <AlertCircle size={18} />
              <span>{error}</span>
            </div>
          )}

          <div className="uplift-actions">
            <button
              type="button"
              className="uplift-reset"
              onClick={handleReset}
              disabled={loading}
            >
              <RotateCcw size={16} />
              Reset
            </button>

            <button
              type="submit"
              className="uplift-submit"
              disabled={loading}
            >
              {loading ? "Estimating..." : "Predict Uplift"}
            </button>
          </div>
        </form>

        <aside className="uplift-result-panel">
          <div className="uplift-result-heading">
            <h2>Uplift Results</h2>
            <p>Estimated effect for each available offer</p>
          </div>

          {!result ? (
            <div className="uplift-empty">
              <div className="uplift-empty-icon">
                <BrainCircuit size={35} />
              </div>
              <h3>Awaiting Estimation</h3>
              <p>
                Submit customer details to compare the estimated
                uplift across offers.
              </p>
            </div>
          ) : (
            <div className="uplift-result-content">
              <div className="best-offer-card">
                <CheckCircle2 size={22} />
                <div>
                  <span>Recommended by model</span>
                  <strong>{formatOfferName(result.best_offer)}</strong>
                </div>
              </div>

              <div className="best-uplift">
                <span>Best estimated uplift</span>
                <strong>
                  {(result.best_offer_uplift * 100).toFixed(2)}%
                </strong>
              </div>

              <div className="offer-list-heading">
                <h3>Uplift by Offer</h3>
                <span>Estimated percentage points</span>
              </div>

              <div className="offer-list">
                {upliftEntries.map(([offer, uplift]) => {
                  const percentage = uplift * 100;

                  return (
                    <div className="offer-row" key={offer}>
                      <div className="offer-row-top">
                        <strong>{formatOfferName(offer)}</strong>
                        <span className={uplift > 0 ? "positive-uplift" : uplift < 0 ? "negative-uplift" : ""}>
                          {percentage > 0 ? "+" : ""}
                          {percentage.toFixed(2)}%
                        </span>
                      </div>

                      <div className="offer-track">
                        <div
                          className={`offer-fill ${
                            uplift > 0
                              ? "offer-positive"
                              : uplift < 0
                                ? "offer-negative"
                                : "offer-neutral"
                          }`}
                          style={{
                            width: `${Math.min(100, Math.abs(percentage))}%`,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="uplift-result-meta">
                <div>
                  <span>Estimator</span>
                  <strong>{formatOfferName(result.estimator)}</strong>
                </div>
                <div>
                  <span>Customer ID</span>
                  <strong>{result.customer_id || "Not provided"}</strong>
                </div>
              </div>

              <div className="uplift-explanation">
                Positive uplift means the model estimates improved
                retention probability under that offer versus control.
                Negative uplift means the estimated effect is worse
                than control.
              </div>
            </div>
          )}

          <div className="uplift-disclaimer">
            These are model estimates, not guaranteed treatment effects
            or observed campaign outcomes.
          </div>
        </aside>
      </div>
    </div>
  );
}
