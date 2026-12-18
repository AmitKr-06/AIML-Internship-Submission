
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertCircle,
  Beaker,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  FlaskConical,
  Plus,
  RefreshCw,
  Search,
  Users,
  X,
} from "lucide-react";

import {
  getExperiments,
  getExperimentById,
  getExperimentParticipants,
  getExperimentResults,
  createExperiment,
} from "../services/api";

import "../styles/experiments.css";

// FORMAT HELPERS

const formatNumber = (value, digits = 2) => {
  if (value === null || value === undefined) return "N/A";

  return Number(value).toLocaleString("en-IN", {
    maximumFractionDigits: digits,
  });
};

const formatINR = (value) => {
  if (value === null || value === undefined) return "N/A";

  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(value);
};

const formatPercent = (value, multiplier = 100) => {
  if (value === null || value === undefined) return "N/A";
  return `${formatNumber(value * multiplier)}%`;
};

const formatPValue = (value) => {
  if (value === null || value === undefined) return "N/A";
  if (Number(value) < 0.001) return "< 0.001";
  return formatNumber(value, 4);
};

const formatDate = (value) => {
  if (!value) return "N/A";

  return new Date(value).toLocaleDateString("en-IN", {
    day: "2-digit",
    month: "short",
    year: "numeric",
  });
};

// METRIC CARD

function MetricCard({ icon: Icon, label, value, description }) {
  return (
    <div className="ex-metric-card">
      <div className="ex-metric-icon">
        <Icon size={21} />
      </div>
      <span>{label}</span>
      <h2>{value}</h2>
      <small>{description}</small>
    </div>
  );
}

// MAIN EXPERIMENTS COMPONENT

function Experiments() {
  const [experiments, setExperiments] = useState([]);
  const [selectedId, setSelectedId] = useState(null);

  const [details, setDetails] = useState(null);
  const [participants, setParticipants] = useState([]);
  const [participantTotal, setParticipantTotal] = useState(0);
  const [participantOffset, setParticipantOffset] = useState(0);
  const [results, setResults] = useState([]);

  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [participantLoading, setParticipantLoading] = useState(false);

  const [error, setError] = useState("");
  const [detailError, setDetailError] = useState("");

  const [search, setSearch] = useState("");
  const [typeFilter, setTypeFilter] = useState("all");

  const [showCreate, setShowCreate] = useState(false);
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState("");
  const [successMessage, setSuccessMessage] = useState("");

  const [form, setForm] = useState({
    experiment_name: "",
    experiment_type: "strategy_ab",
    strategy: "Uplift-based",
    budget_inr: "30000",
    treatment_share: "0.5",
    randomization_seed: "42",
    campaign_id: "",
    design_description: "",
    is_synthetic: true,
  });

  // LOAD EXPERIMENT LIST

  const loadExperiments = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const response = await getExperiments(100, 0);

      if (response.status !== "success") {
        throw new Error("Unable to retrieve experiments.");
      }

      setExperiments(response.data || []);

      return response.data || [];
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          err.message ||
          "Failed to load experiments."
      );

      return [];
    } finally {
      setLoading(false);
    }
  }, []);

  // LOAD SELECTED EXPERIMENT DETAILS

  const loadExperimentDetails = useCallback(async (experimentId) => {
    setDetailLoading(true);
    setDetailError("");

    setDetails(null);
    setParticipants([]);
    setParticipantTotal(0);
    setParticipantOffset(0);
    setResults([]);

    try {
      const [detailResponse, participantResponse, resultResponse] =
        await Promise.all([
          getExperimentById(experimentId),
          getExperimentParticipants(experimentId, 10, 0),
          getExperimentResults(experimentId),
        ]);

      setDetails(detailResponse.data);

      setParticipants(
        participantResponse.data?.participants || []
      );

      setParticipantTotal(
        participantResponse.data?.total_participants || 0
      );

      setResults(
        resultResponse.data?.results || []
      );
    } catch (err) {
      setDetailError(
        err.response?.data?.detail ||
          err.message ||
          "Unable to load experiment details."
      );
    } finally {
      setDetailLoading(false);
    }
  }, []);

  // INITIAL DATA LOAD

  useEffect(() => {
    loadExperiments();
  }, [loadExperiments]);

  // SELECT EXPERIMENT

  const handleSelectExperiment = (experimentId) => {
    setSelectedId(experimentId);
    setSuccessMessage("");
    loadExperimentDetails(experimentId);
  };

  // LOAD MORE PARTICIPANTS

  const loadMoreParticipants = async () => {
    if (!selectedId || participantLoading) return;

    const nextOffset = participantOffset + 10;

    setParticipantLoading(true);

    try {
      const response = await getExperimentParticipants(
        selectedId,
        10,
        nextOffset
      );

      const newParticipants =
        response.data?.participants || [];

      setParticipants((previous) => [
        ...previous,
        ...newParticipants,
      ]);

      setParticipantOffset(nextOffset);
    } catch (err) {
      setDetailError(
        err.response?.data?.detail ||
          "Unable to load more participants."
      );
    } finally {
      setParticipantLoading(false);
    }
  };

  // SEARCH AND FILTER

  const filteredExperiments = useMemo(() => {
    return experiments.filter((experiment) => {
      const matchesSearch =
        experiment.experiment_name
          .toLowerCase()
          .includes(search.toLowerCase()) ||
        String(experiment.experiment_id).includes(search);

      const matchesType =
        typeFilter === "all" ||
        experiment.experiment_type === typeFilter;

      return matchesSearch && matchesType;
    });
  }, [experiments, search, typeFilter]);

  // SUMMARY METRICS

  const summary = useMemo(() => {
    return experiments.reduce(
      (acc, experiment) => {
        acc.participants += experiment.participant_count || 0;
        acc.results += experiment.result_count || 0;

        if (experiment.is_synthetic) {
          acc.synthetic += 1;
        }

        return acc;
      },
      {
        participants: 0,
        results: 0,
        synthetic: 0,
      }
    );
  }, [experiments]);

  // CREATE FORM HANDLING

  const handleFormChange = (event) => {
    const { name, value, type, checked } = event.target;

    setForm((previous) => ({
      ...previous,
      [name]: type === "checkbox" ? checked : value,
    }));
  };

  // CREATE EXPERIMENT

  const handleCreateExperiment = async (event) => {
    event.preventDefault();

    setCreating(true);
    setCreateError("");
    setSuccessMessage("");

    const payload = {
      experiment_name: form.experiment_name.trim(),
      experiment_type: form.experiment_type,
      is_synthetic: form.is_synthetic,
      treatment_share: Number(form.treatment_share),
      randomization_seed: Number(form.randomization_seed),
      campaign_id: form.campaign_id
        ? Number(form.campaign_id)
        : null,
      design_description:
        form.design_description.trim() || null,
    };

    if (form.experiment_type === "strategy_ab") {
      payload.strategy = form.strategy;
      payload.budget_inr = Number(form.budget_inr);
    }

    try {
      const response = await createExperiment(payload);

      if (response.status !== "success") {
        throw new Error("Experiment creation failed.");
      }

      const created = response.data;

      setShowCreate(false);

      setForm({
        experiment_name: "",
        experiment_type: "strategy_ab",
        strategy: "Uplift-based",
        budget_inr: "30000",
        treatment_share: "0.5",
        randomization_seed: "42",
        campaign_id: "",
        design_description: "",
        is_synthetic: true,
      });

      await loadExperiments();

      setSuccessMessage(
        `Experiment "${created.experiment_name}" created successfully (ID: ${created.experiment_id}).`
      );

      setSelectedId(created.experiment_id);

      await loadExperimentDetails(created.experiment_id);
    } catch (err) {
      setCreateError(
        err.response?.data?.detail ||
          err.message ||
          "Unable to create experiment."
      );
    } finally {
      setCreating(false);
    }
  };

  // PAGE UI

  return (
    <div className="page-container experiments-page">
      <div className="page-heading ex-heading">
        <div>
          <span className="ex-eyebrow">EXPERIMENT MANAGEMENT</span>
          <h1>Experiments & A/B Testing</h1>
          <p>
            Compare retention strategies, treatment groups and
            experimental outcomes.
          </p>
        </div>

        <div className="ex-heading-actions">
          <button
            className="ex-secondary-button"
            onClick={loadExperiments}
            disabled={loading}
          >
            <RefreshCw size={16} />
            Refresh
          </button>

          <button
            className="ex-primary-button"
            onClick={() => {
              setCreateError("");
              setShowCreate(true);
            }}
          >
            <Plus size={17} />
            New Experiment
          </button>
        </div>
      </div>

      {successMessage && (
        <div className="ex-success-message">
          <CheckCircle2 size={18} />
          {successMessage}
          <button onClick={() => setSuccessMessage("")}>
            <X size={16} />
          </button>
        </div>
      )}

      {error && (
        <div className="ex-error-message">
          <AlertCircle size={18} />
          {error}
          <button onClick={loadExperiments}>Retry</button>
        </div>
      )}

      {/* SUMMARY METRICS */}

      <div className="ex-metrics-grid">
        <MetricCard
          icon={FlaskConical}
          label="Total Experiments"
          value={experiments.length}
          description="Stored experiments"
        />

        <MetricCard
          icon={Users}
          label="Total Participants"
          value={formatNumber(summary.participants, 0)}
          description="Across loaded experiments"
        />

        <MetricCard
          icon={Activity}
          label="Result Records"
          value={formatNumber(summary.results, 0)}
          description="Statistical result records"
        />

        <MetricCard
          icon={Beaker}
          label="Synthetic Experiments"
          value={summary.synthetic}
          description="Marked as synthetic"
        />
      </div>

      {/* SYNTHETIC DATA NOTICE */}

      <div className="ex-data-notice">
        <AlertCircle size={19} />
        <div>
          <strong>Important: Synthetic experiment data</strong>
          <p>
            Your current experiment records use synthetic data.
            Retention lift, ROI and profit figures are simulation
            estimates, not verified real-world business outcomes.
          </p>
        </div>
      </div>

      {/* EXPERIMENT REGISTRY */}

      <section className="ex-panel">
        <div className="ex-section-heading">
          <div>
            <h2>Experiment Registry</h2>
            <p>
              Browse and select an experiment to inspect its data.
            </p>
          </div>

          <span className="ex-count">
            {filteredExperiments.length} records
          </span>
        </div>

        <div className="ex-filters">
          <div className="ex-search">
            <Search size={17} />
            <input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search by name or ID..."
            />
          </div>

          <select
            value={typeFilter}
            onChange={(event) => setTypeFilter(event.target.value)}
          >
            <option value="all">All experiment types</option>
            <option value="strategy_ab">Strategy A/B</option>
            <option value="pilot_multi_arm">Pilot multi-arm</option>
          </select>
        </div>

        {loading ? (
          <div className="ex-loading">
            Loading experiments...
          </div>
        ) : filteredExperiments.length === 0 ? (
          <div className="ex-empty">
            No experiments match your search.
          </div>
        ) : (
          <div className="ex-table-wrapper">
            <table className="ex-table">
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Type</th>
                  <th>Strategy</th>
                  <th>Budget</th>
                  <th>Participants</th>
                  <th>Results</th>
                  <th>Data</th>
                  <th></th>
                </tr>
              </thead>

              <tbody>
                {filteredExperiments.map((experiment) => (
                  <tr
                    key={experiment.experiment_id}
                    className={
                      selectedId === experiment.experiment_id
                        ? "ex-selected-row"
                        : ""
                    }
                    onClick={() =>
                      handleSelectExperiment(experiment.experiment_id)
                    }
                  >
                    <td>
                      <strong>{experiment.experiment_name}</strong>
                      <small>
                        ID #{experiment.experiment_id} ·{" "}
                        {formatDate(experiment.created_at)}
                      </small>
                    </td>

                    <td>
                      <span className="ex-type-badge">
                        {experiment.experiment_type === "strategy_ab"
                          ? "Strategy A/B"
                          : "Multi-arm"}
                      </span>
                    </td>

                    <td>
                      {experiment.strategy || "Multiple arms"}
                    </td>

                    <td>
                      {experiment.budget_inr == null
                        ? "—"
                        : formatINR(experiment.budget_inr)}
                    </td>

                    <td>
                      {formatNumber(experiment.participant_count, 0)}
                    </td>

                    <td>
                      {formatNumber(experiment.result_count, 0)}
                    </td>

                    <td>
                      <span
                        className={
                          experiment.is_synthetic
                            ? "ex-synthetic-badge"
                            : "ex-real-badge"
                        }
                      >
                        {experiment.is_synthetic
                          ? "Synthetic"
                          : "Non-synthetic"}
                      </span>
                    </td>

                    <td>
                      <ChevronRight size={18} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* EXPERIMENT ANALYSIS */}

      <section className="ex-panel ex-detail-panel">
        <div className="ex-section-heading">
          <div>
            <h2>Experiment Analysis</h2>
            <p>
              Select an experiment above to inspect participants and
              statistical results.
            </p>
          </div>
        </div>

        {!selectedId && (
          <div className="ex-empty">
            <FlaskConical size={30} />
            <h3>No experiment selected</h3>
            <p>
              Select an experiment from the registry above.
            </p>
          </div>
        )}

        {detailLoading && (
          <div className="ex-loading">
            Loading experiment analysis...
          </div>
        )}

        {detailError && (
          <div className="ex-error-message">
            <AlertCircle size={18} />
            {detailError}
          </div>
        )}

        {details && !detailLoading && (
          <>
            <div className="ex-detail-header">
              <div>
                <span className="ex-eyebrow">
                  EXPERIMENT #{details.experiment_id}
                </span>
                <h3>{details.experiment_name}</h3>
                <p>
                  {details.design_description ||
                    "No design description provided."}
                </p>
              </div>

              <span className="ex-type-badge">
                {details.experiment_type === "strategy_ab"
                  ? "Strategy A/B"
                  : "Pilot Multi-arm"}
              </span>
            </div>

            <div className="ex-detail-grid">
              <div>
                <span>Strategy</span>
                <strong>
                  {details.strategy || "Multi-arm pilot"}
                </strong>
              </div>

              <div>
                <span>Budget</span>
                <strong>
                  {details.budget_inr == null
                    ? "N/A"
                    : formatINR(details.budget_inr)}
                </strong>
              </div>

              <div>
                <span>Treatment Share</span>
                <strong>
                  {formatPercent(details.treatment_share)}
                </strong>
              </div>

              <div>
                <span>Randomization Seed</span>
                <strong>
                  {details.randomization_seed ?? "N/A"}
                </strong>
              </div>

              <div>
                <span>Participants</span>
                <strong>
                  {formatNumber(details.participant_count, 0)}
                </strong>
              </div>

              <div>
                <span>Result Records</span>
                <strong>
                  {formatNumber(details.result_count, 0)}
                </strong>
              </div>
            </div>

            {/* PARTICIPANTS */}

            <div className="ex-subsection">
              <div className="ex-subsection-heading">
                <h3>Participant Records</h3>
                <span>
                  {formatNumber(participantTotal, 0)} total
                </span>
              </div>

              {participants.length === 0 ? (
                <div className="ex-empty">
                  No participant records found.
                </div>
              ) : (
                <div className="ex-table-wrapper">
                  <table className="ex-table ex-participant-table">
                    <thead>
                      <tr>
                        <th>Customer ID</th>
                        <th>Arm</th>
                        <th>Offer ID</th>
                        <th>Retained</th>
                        <th>Churn Probability</th>
                        <th>CLV</th>
                        <th>Cost</th>
                      </tr>
                    </thead>

                    <tbody>
                      {participants.map((participant) => (
                        <tr key={participant.participant_id}>
                          <td>{participant.customer_id}</td>

                          <td>
                            <span
                              className={
                                participant.arm === "treatment"
                                  ? "ex-treatment-badge"
                                  : "ex-control-badge"
                              }
                            >
                              {participant.arm}
                            </span>
                          </td>

                          <td>
                            {participant.offer_id ?? "—"}
                          </td>

                          <td>
                            {participant.retained === null
                              ? "N/A"
                              : participant.retained
                                ? "Yes"
                                : "No"}
                          </td>

                          <td>
                            {formatPercent(
                              participant.churn_probability
                            )}
                          </td>

                          <td>
                            {formatINR(participant.clv_inr)}
                          </td>

                          <td>
                            {formatINR(participant.cost_inr)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {participants.length < participantTotal && (
                <button
                  className="ex-load-more"
                  onClick={loadMoreParticipants}
                  disabled={participantLoading}
                >
                  {participantLoading
                    ? "Loading..."
                    : "Load More Participants"}
                  <ChevronDown size={16} />
                </button>
              )}
            </div>

            {/* STATISTICAL RESULTS */}

            <div className="ex-subsection">
              <div className="ex-subsection-heading">
                <h3>Statistical Results</h3>
                <span>
                  {results.length} result records
                </span>
              </div>

              {results.length === 0 ? (
                <div className="ex-empty">
                  No statistical results are available for this experiment.
                </div>
              ) : (
                results.map((result) => (
                  <div
                    className="ex-result-card"
                    key={result.result_id}
                  >
                    <div className="ex-result-heading">
                      <div>
                        <span>COMPARISON</span>
                        <h4>{result.comparison}</h4>
                      </div>

                      <span className="ex-result-id">
                        Result #{result.result_id}
                      </span>
                    </div>

                    <div className="ex-result-grid">
                      <div>
                        <span>Treatment Retention</span>
                        <strong>
                          {formatPercent(result.retention_treatment)}
                        </strong>
                      </div>

                      <div>
                        <span>Control Retention</span>
                        <strong>
                          {formatPercent(result.retention_control)}
                        </strong>
                      </div>

                      <div>
                        <span>Absolute Lift</span>
                        <strong className="ex-positive-value">
                          {formatPercent(result.absolute_lift)}
                        </strong>
                      </div>

                      <div>
                        <span>Relative Lift</span>
                        <strong>
                          {formatPercent(result.relative_lift_pct, 1)}
                        </strong>
                      </div>

                      <div>
                        <span>Treatment Sample</span>
                        <strong>
                          {formatNumber(result.n_treatment, 0)}
                        </strong>
                      </div>

                      <div>
                        <span>Control Sample</span>
                        <strong>
                          {formatNumber(result.n_control, 0)}
                        </strong>
                      </div>

                      <div>
                        <span>Z-test p-value</span>
                        <strong>
                          {formatPValue(result.p_value_z)}
                        </strong>
                      </div>

                      <div>
                        <span>Confidence Interval</span>
                        <strong>
                          {result.ci_lower == null ||
                          result.ci_upper == null
                            ? "N/A"
                            : `${formatPercent(result.ci_lower)} – ${formatPercent(result.ci_upper)}`}
                        </strong>
                      </div>

                      <div>
                        <span>Estimated ROI</span>
                        <strong>
                          {result.roi == null
                            ? "N/A"
                            : `${formatNumber(result.roi)}x`}
                        </strong>
                      </div>

                      <div>
                        <span>Campaign Cost</span>
                        <strong>
                          {formatINR(result.campaign_cost_inr)}
                        </strong>
                      </div>

                      <div>
                        <span>Estimated Profit</span>
                        <strong className="ex-positive-value">
                          {formatINR(
                            result.est_incremental_profit_inr
                          )}
                        </strong>
                      </div>

                      <div>
                        <span>Incremental Retained</span>
                        <strong>
                          {formatNumber(
                            result.est_incremental_retained
                          )}
                        </strong>
                      </div>
                    </div>

                    <div className="ex-profit-comparison">
                      <div>
                        <span>Simulated Expected Profit</span>
                        <strong>
                          {formatINR(
                            result.sim_expected_profit_inr
                          )}
                        </strong>
                      </div>

                      <div>
                        <span>Simulated Realized Profit</span>
                        <strong>
                          {formatINR(
                            result.sim_realized_profit_inr
                          )}
                        </strong>
                      </div>
                    </div>

                    <p className="ex-simulation-note">
                      {result.is_synthetic
                        ? "These metrics are based on synthetic simulation data. They should not be interpreted as actual customer retention or realized business profit."
                        : "Review the experiment design and data source before interpreting these results."}
                    </p>
                  </div>
                ))
              )}
            </div>
          </>
        )}
      </section>

      {/* CREATE EXPERIMENT MODAL */}

      {showCreate && (
        <div
          className="ex-modal-backdrop"
          onMouseDown={(event) => {
            if (
              event.target === event.currentTarget &&
              !creating
            ) {
              setShowCreate(false);
            }
          }}
        >
          <div className="ex-modal">
            <div className="ex-modal-header">
              <div>
                <span className="ex-eyebrow">
                  EXPERIMENT SETUP
                </span>
                <h2>Create New Experiment</h2>
              </div>

              <button
                type="button"
                onClick={() => setShowCreate(false)}
                disabled={creating}
                aria-label="Close form"
              >
                <X size={20} />
              </button>
            </div>

            {createError && (
              <div className="ex-error-message">
                <AlertCircle size={18} />
                {createError}
              </div>
            )}

            <form onSubmit={handleCreateExperiment}>
              <label>
                Experiment Name
                <input
                  name="experiment_name"
                  value={form.experiment_name}
                  onChange={handleFormChange}
                  minLength={3}
                  maxLength={200}
                  required
                  placeholder="e.g. Retention Strategy Test"
                />
              </label>

              <label>
                Experiment Type
                <select
                  name="experiment_type"
                  value={form.experiment_type}
                  onChange={handleFormChange}
                >
                  <option value="strategy_ab">
                    Strategy A/B
                  </option>
                  <option value="pilot_multi_arm">
                    Pilot Multi-arm
                  </option>
                </select>
              </label>

              {form.experiment_type === "strategy_ab" && (
                <>
                  <label>
                    Strategy
                    <select
                      name="strategy"
                      value={form.strategy}
                      onChange={handleFormChange}
                      required
                    >
                      <option value="Random">Random</option>
                      <option value="Churn-only">Churn-only</option>
                      <option value="Uplift-based">Uplift-based</option>
                      <option value="Optimized">Optimized</option>
                      <option value="Churn ranking + best offer">
                        Churn ranking + best offer
                      </option>
                    </select>
                  </label>

                  <label>
                    Budget (INR)
                    <input
                      type="number"
                      name="budget_inr"
                      value={form.budget_inr}
                      onChange={handleFormChange}
                      min="0.01"
                      step="0.01"
                      required
                    />
                  </label>
                </>
              )}

              <label>
                Treatment Share
                <input
                  type="number"
                  name="treatment_share"
                  value={form.treatment_share}
                  onChange={handleFormChange}
                  min="0.01"
                  max="0.99"
                  step="0.01"
                  required
                />
                <small>
                  Enter a decimal between 0 and 1. Example: 0.5 means
                  50% treatment and 50% control.
                </small>
              </label>

              <label>
                Randomization Seed
                <input
                  type="number"
                  name="randomization_seed"
                  value={form.randomization_seed}
                  onChange={handleFormChange}
                />
              </label>

              <label>
                Campaign ID (Optional)
                <input
                  type="number"
                  name="campaign_id"
                  value={form.campaign_id}
                  onChange={handleFormChange}
                  min="1"
                  placeholder="Leave blank if not linked"
                />
              </label>

              <label>
                Design Description (Optional)
                <textarea
                  name="design_description"
                  value={form.design_description}
                  onChange={handleFormChange}
                  rows="3"
                  placeholder="Describe the experiment design..."
                />
              </label>

              <label className="ex-checkbox-label">
                <input
                  type="checkbox"
                  name="is_synthetic"
                  checked={form.is_synthetic}
                  onChange={handleFormChange}
                />
                Mark this experiment as synthetic
              </label>

              <div className="ex-form-note">
                Creating an experiment creates its registry record.
                It does not automatically assign participants or
                generate statistical results.
              </div>

              <div className="ex-modal-actions">
                <button
                  type="button"
                  className="ex-secondary-button"
                  onClick={() => setShowCreate(false)}
                  disabled={creating}
                >
                  Cancel
                </button>

                <button
                  type="submit"
                  className="ex-primary-button"
                  disabled={creating}
                >
                  {creating ? "Creating..." : "Create Experiment"}
                  <Plus size={16} />
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

export default Experiments;
