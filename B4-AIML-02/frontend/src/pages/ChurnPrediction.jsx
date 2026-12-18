
import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  UserRound,
  RotateCcw,
  BrainCircuit,
} from "lucide-react";

import { predictChurn } from "../services/api";
import "../styles/churn.css";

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

const fields = [
  {
    section: "Customer Information",
    items: [
      {
        name: "customer_id",
        label: "Customer ID",
        type: "text",
        optional: true,
        placeholder: "Optional customer identifier",
      },
      {
        name: "tenure",
        label: "Tenure (months)",
        type: "number",
        min: 0,
        max: 100,
      },
      {
        name: "MonthlyCharges",
        label: "Monthly Charges (₹)",
        type: "number",
        min: 0,
        max: 200,
        step: "0.01",
      },
      {
        name: "TotalCharges",
        label: "Total Charges (₹)",
        type: "number",
        min: 0,
        max: 20000,
        step: "0.01",
      },
    ],
  },
  {
    section: "Customer Profile",
    items: [
      {
        name: "SeniorCitizen",
        label: "Senior Citizen",
        options: ["No", "Yes"],
      },
      {
        name: "Partner",
        label: "Has Partner",
        options: ["No", "Yes"],
      },
      {
        name: "Dependents",
        label: "Has Dependents",
        options: ["No", "Yes"],
      },
      {
        name: "PaperlessBilling",
        label: "Paperless Billing",
        options: ["No", "Yes"],
      },
    ],
  },
  {
    section: "Services",
    items: [
      {
        name: "MultipleLines",
        label: "Multiple Lines",
        options: ["No", "Yes", "No phone service"],
      },
      {
        name: "InternetService",
        label: "Internet Service",
        options: ["DSL", "Fiber optic", "No"],
      },
      {
        name: "OnlineSecurity",
        label: "Online Security",
        options: ["No", "Yes", "No internet service"],
      },
      {
        name: "OnlineBackup",
        label: "Online Backup",
        options: ["No", "Yes", "No internet service"],
      },
      {
        name: "DeviceProtection",
        label: "Device Protection",
        options: ["No", "Yes", "No internet service"],
      },
      {
        name: "TechSupport",
        label: "Tech Support",
        options: ["No", "Yes", "No internet service"],
      },
      {
        name: "StreamingTV",
        label: "Streaming TV",
        options: ["No", "Yes", "No internet service"],
      },
      {
        name: "StreamingMovies",
        label: "Streaming Movies",
        options: ["No", "Yes", "No internet service"],
      },
    ],
  },
  {
    section: "Contract & Payment",
    items: [
      {
        name: "Contract",
        label: "Contract Type",
        options: ["Month-to-month", "One year", "Two year"],
      },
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

function FormField({ field, value, onChange }) {
  return (
    <div className="churn-field">
      <label htmlFor={field.name}>
        {field.label}
        {field.optional && (
          <span className="optional-label">Optional</span>
        )}
      </label>

      {field.options ? (
        <select
          id={field.name}
          name={field.name}
          value={value}
          onChange={onChange}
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
          id={field.name}
          name={field.name}
          type={field.type}
          value={value}
          onChange={onChange}
          placeholder={field.placeholder || ""}
          min={field.min}
          max={field.max}
          step={field.step}
          required={!field.optional}
        />
      )}
    </div>
  );
}

export default function ChurnPrediction() {
  const [form, setForm] = useState(initialForm);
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
      const response = await predictChurn(payload);

      if (response.status !== "success" || !response.data) {
        throw new Error("The API returned an unexpected response.");
      }

      setResult(response.data);
    } catch (err) {
      const detail = err.response?.data?.detail;

      setError(
        typeof detail === "string"
          ? detail
          : err.message || "Unable to generate prediction."
      );
    } finally {
      setLoading(false);
    }
  };

  const probability = result
    ? result.churn_probability * 100
    : 0;

  const isHighRisk = result?.predicted_churn === 1;

  return (
    <div className="page-container churn-page">
      <div className="churn-header">
        <div>
          <h1>Churn Prediction</h1>
          <p>
            Predict customer churn probability using the trained
            ChurnShield machine learning model.
          </p>
        </div>

        <div className="model-indicator">
          <BrainCircuit size={18} />
          <span>ML Model Connected</span>
        </div>
      </div>

      <div className="churn-info">
        <Activity size={18} />
        <span>
          Enter customer information to estimate their probability
          of churning. The prediction uses your existing trained model.
        </span>
      </div>

      <div className="churn-layout">
        <form className="churn-form" onSubmit={handleSubmit}>
          <div className="form-title">
            <div>
              <h2>Customer Details</h2>
              <p>Complete the required customer information.</p>
            </div>
            <UserRound size={23} />
          </div>

          {fields.map((section) => (
            <section className="form-section" key={section.section}>
              <h3>{section.section}</h3>

              <div className="churn-fields-grid">
                {section.items.map((field) => (
                  <FormField
                    key={field.name}
                    field={field}
                    value={form[field.name]}
                    onChange={handleChange}
                  />
                ))}
              </div>
            </section>
          ))}

          {error && (
            <div className="churn-error">
              <AlertTriangle size={18} />
              <span>{error}</span>
            </div>
          )}

          <div className="form-actions">
            <button
              type="button"
              className="reset-button"
              onClick={handleReset}
              disabled={loading}
            >
              <RotateCcw size={16} />
              Reset
            </button>

            <button
              type="submit"
              className="predict-button"
              disabled={loading}
            >
              {loading ? "Predicting..." : "Predict Churn"}
            </button>
          </div>
        </form>

        <aside className="prediction-panel">
          <div className="prediction-panel-heading">
            <h2>Prediction Result</h2>
            <p>Model-generated customer risk assessment</p>
          </div>

          {!result ? (
            <div className="empty-prediction">
              <div className="empty-prediction-icon">
                <BrainCircuit size={35} />
              </div>
              <h3>Awaiting Prediction</h3>
              <p>
                Submit the customer details to see the churn
                probability and risk classification.
              </p>
            </div>
          ) : (
            <div className="prediction-result">
              <div
                className={`result-status ${
                  isHighRisk ? "high-risk" : "low-risk"
                }`}
              >
                {isHighRisk ? (
                  <AlertTriangle size={23} />
                ) : (
                  <CheckCircle2 size={23} />
                )}

                <div>
                  <span>Prediction</span>
                  <strong>{result.prediction}</strong>
                </div>
              </div>

              <div className="probability-section">
                <span className="result-label">
                  Churn Probability
                </span>

                <strong className="probability-value">
                  {probability.toFixed(2)}%
                </strong>

                <div className="probability-track">
                  <div
                    className={`probability-fill ${
                      isHighRisk ? "high-risk-fill" : "low-risk-fill"
                    }`}
                    style={{
                      width: `${Math.min(100, Math.max(0, probability))}%`,
                    }}
                  />
                </div>
              </div>

              <div className="result-details">
                <div>
                  <span>Model threshold</span>
                  <strong>
                    {(result.threshold * 100).toFixed(0)}%
                  </strong>
                </div>

                <div>
                  <span>Predicted class</span>
                  <strong>{result.predicted_churn}</strong>
                </div>

                <div>
                  <span>Customer ID</span>
                  <strong>{result.customer_id || "Not provided"}</strong>
                </div>
              </div>

              <div className="result-explanation">
                {isHighRisk
                  ? "The predicted probability meets or exceeds the configured threshold. This customer is classified as likely to churn."
                  : "The predicted probability is below the configured threshold. This customer is classified as not likely to churn."}
              </div>
            </div>
          )}

          <div className="threshold-note">
            <span className="threshold-dot" />
            <span>
              Classification threshold is supplied by the backend model
              configuration.
            </span>
          </div>
        </aside>
      </div>
    </div>
  );
}
