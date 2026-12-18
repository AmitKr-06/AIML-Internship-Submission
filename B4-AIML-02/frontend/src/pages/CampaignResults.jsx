
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  RefreshCw,
  Users,
  Wallet,
  TrendingUp,
  Target,
  CalendarDays,
  Filter,
  Database,
  CheckCircle2,
  AlertCircle,
  Loader2,
} from "lucide-react";

import { getCampaignResults } from "../services/api";
import "../styles/campaign-results.css";

const formatINR = (value) =>
  new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(value ?? 0);

const formatNumber = (value, digits = 2) =>
  value == null
    ? "N/A"
    : Number(value).toLocaleString("en-IN", {
        maximumFractionDigits: digits,
      });

const formatPercentage = (value) =>
  value == null ? "N/A" : `${formatNumber(value * 100)}%`;

function MetricCard({ icon: Icon, label, value, description }) {
  return (
    <div className="cr-metric-card">
      <div className="cr-metric-icon">
        <Icon size={21} />
      </div>
      <p>{label}</p>
      <h2>{value}</h2>
      <span>{description}</span>
    </div>
  );
}

function CampaignResults() {
  const [campaigns, setCampaigns] = useState([]);
  const [campaignOptions, setCampaignOptions] = useState([]);
  const [selectedCampaign, setSelectedCampaign] = useState("all");
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");

  const loadCampaigns = useCallback(
    async (campaignId = null, refresh = false) => {
      if (refresh) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }

      setError("");

      try {
        const response = await getCampaignResults(campaignId);

        if (response.status !== "success") {
          throw new Error("Unable to retrieve campaign results.");
        }

        const results = response.data || [];

        setCampaigns(results);

        // Keep the complete campaign list available in the dropdown.
        if (campaignId === null) {
          setCampaignOptions(results);
        }
      } catch (err) {
        setError(
          err.response?.data?.detail ||
            err.message ||
            "Failed to load campaign results."
        );
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    []
  );

  useEffect(() => {
    loadCampaigns();
  }, [loadCampaigns]);

  const handleFilterChange = (event) => {
    const value = event.target.value;

    setSelectedCampaign(value);

    loadCampaigns(value === "all" ? null : Number(value));
  };

  const handleRefresh = () => {
    loadCampaigns(
      selectedCampaign === "all" ? null : Number(selectedCampaign),
      true
    );
  };

  const totals = useMemo(() => {
    return campaigns.reduce(
      (acc, campaign) => {
        const performance = campaign.performance || {};

        acc.assigned += performance.assigned_customers || 0;
        acc.cost += performance.total_cost_inr || 0;
        acc.expected += performance.total_expected_value_inr || 0;
        acc.net += performance.total_net_value_inr || 0;

        return acc;
      },
      { assigned: 0, cost: 0, expected: 0, net: 0 }
    );
  }, [campaigns]);

  const syntheticCount = campaigns.filter(
    (campaign) => campaign.is_synthetic
  ).length;

  return (
    <div className="page-container campaign-results-page">
      <div className="page-heading cr-page-heading">
        <div>
          <span className="cr-eyebrow">CAMPAIGN MANAGEMENT</span>
          <h1>Campaign Results</h1>
          <p>
            Monitor stored campaign performance and customer retention value.
          </p>
        </div>

        <button
          className="cr-refresh-button"
          onClick={handleRefresh}
          disabled={loading || refreshing}
        >
          <RefreshCw
            size={17}
            className={refreshing ? "cr-spin" : ""}
          />
          Refresh
        </button>
      </div>

      <div className="cr-filter-panel">
        <div className="cr-filter-label">
          <Filter size={18} />
          <span>Filter Campaign</span>
        </div>

        <select
          value={selectedCampaign}
          onChange={handleFilterChange}
          disabled={loading || refreshing}
        >
          <option value="all">All Campaigns</option>

          {campaignOptions.map((campaign) => (
            <option
              key={campaign.campaign_id}
              value={campaign.campaign_id}
            >
              #{campaign.campaign_id} - {campaign.campaign_name}
            </option>
          ))}
        </select>

        <span className="cr-record-count">
          {campaigns.length} campaign
          {campaigns.length !== 1 ? "s" : ""}
        </span>
      </div>

      {error && (
        <div className="cr-error">
          <AlertCircle size={19} />
          <span>{error}</span>

          <button
            type="button"
            onClick={handleRefresh}
            disabled={loading || refreshing}
          >
            Retry
          </button>
        </div>
      )}

      {loading ? (
        <div className="cr-loading">
          <Loader2 size={30} className="cr-spin" />
          <p>Loading campaign results...</p>
        </div>
      ) : (
        <>
          {campaigns.length > 0 && (
            <>
              <div className="cr-metrics-grid">
                <MetricCard
                  icon={Target}
                  label="Total Campaigns"
                  value={campaigns.length}
                  description="Stored campaigns"
                />

                <MetricCard
                  icon={Users}
                  label="Assigned Customers"
                  value={formatNumber(totals.assigned, 0)}
                  description="Across selected campaigns"
                />

                <MetricCard
                  icon={Wallet}
                  label="Total Campaign Spend"
                  value={formatINR(totals.cost)}
                  description="Recorded assignment cost"
                />

                <MetricCard
                  icon={TrendingUp}
                  label="Total Net Value"
                  value={formatINR(totals.net)}
                  description="Stored estimated net value"
                />
              </div>

              <div className="cr-data-notice">
                <Database size={19} />

                <div>
                  <strong>Synthetic dataset</strong>

                  <p>
                    {syntheticCount} of {campaigns.length} displayed campaigns
                    are marked synthetic. Performance values are model-based
                    estimates, not verified real-world outcomes.
                  </p>
                </div>
              </div>

              <div className="cr-campaign-list">
                {campaigns.map((campaign) => {
                  const performance = campaign.performance || {};

                  return (
                    <article
                      className="cr-campaign-card"
                      key={campaign.campaign_id}
                    >
                      <div className="cr-campaign-card-header">
                        <div>
                          <span className="cr-campaign-id">
                            CAMPAIGN #{campaign.campaign_id}
                          </span>

                          <h2>{campaign.campaign_name}</h2>

                          <p className="cr-strategy">
                            Strategy:{" "}
                            {(campaign.strategy || "N/A").replaceAll("_", " ")}
                          </p>
                        </div>

                        <div className="cr-card-badges">
                          <span className="cr-status-badge">
                            {campaign.status || "Unknown"}
                          </span>

                          {campaign.is_synthetic && (
                            <span className="cr-synthetic-badge">
                              Synthetic
                            </span>
                          )}
                        </div>
                      </div>

                      <div className="cr-campaign-budget">
                        <span>Campaign Budget</span>
                        <strong>{formatINR(campaign.budget_inr)}</strong>
                      </div>

                      <div className="cr-campaign-metrics">
                        <div>
                          <span>Assigned Customers</span>
                          <strong>
                            {formatNumber(
                              performance.assigned_customers,
                              0
                            )}
                          </strong>
                        </div>

                        <div>
                          <span>Total Cost</span>
                          <strong>
                            {formatINR(performance.total_cost_inr)}
                          </strong>
                        </div>

                        <div>
                          <span>Average Uplift</span>
                          <strong>
                            {formatPercentage(
                              performance.avg_estimated_uplift
                            )}
                          </strong>
                        </div>

                        <div>
                          <span>Average Churn Probability</span>
                          <strong>
                            {formatPercentage(
                              performance.avg_churn_probability
                            )}
                          </strong>
                        </div>

                        <div>
                          <span>Expected Value</span>
                          <strong>
                            {formatINR(
                              performance.total_expected_value_inr
                            )}
                          </strong>
                        </div>

                        <div>
                          <span>Net Value</span>
                          <strong className="cr-net-value">
                            {formatINR(performance.total_net_value_inr)}
                          </strong>
                        </div>
                      </div>

                      <div className="cr-campaign-dates">
                        <span>
                          <CalendarDays size={15} />
                          Start: {campaign.start_date || "Not scheduled"}
                        </span>

                        <span>
                          <CalendarDays size={15} />
                          End: {campaign.end_date || "Not scheduled"}
                        </span>
                      </div>
                    </article>
                  );
                })}
              </div>
            </>
          )}

          {campaigns.length === 0 && !error && (
            <div className="cr-empty-state">
              <CheckCircle2 size={30} />
              <h3>No campaign records found</h3>
              <p>
                There are no campaigns matching the selected filter.
              </p>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default CampaignResults;
