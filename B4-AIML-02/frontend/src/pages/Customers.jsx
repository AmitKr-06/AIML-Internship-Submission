
import { useCallback, useEffect, useState } from "react";
import {
  Search,
  Users,
  UserRound,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
  X,
  AlertCircle,
  TrendingUp,
  Target,
  Megaphone,
  CalendarDays,
  CreditCard,
  Wifi,
  Eye,
} from "lucide-react";

import { getCustomers, getCustomerById } from "../services/api";
import "../styles/customers.css";

const PAGE_SIZE = 20;

const formatCurrency = (value) =>
  new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(Number(value) || 0);

const formatDate = (value) => {
  if (!value) return "—";
  return new Date(value).toLocaleString("en-IN", {
    dateStyle: "medium",
    timeStyle: "short",
  });
};

function StatusBadge({ children, type = "neutral" }) {
  return <span className={`customer-badge ${type}`}>{children}</span>;
}

function CustomerDetailModal({ customer, onClose }) {
  if (!customer) return null;

  const prediction = customer.prediction || {};
  const campaignHistory = customer.campaign_history || [];

  return (
    <div className="customer-modal-backdrop" onClick={onClose}>
      <section
        className="customer-detail-modal"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="customer-modal-header">
          <div>
            <span className="customer-eyebrow">CUSTOMER PROFILE</span>
            <h2>{customer.customer_id}</h2>
            <p>Complete customer information and activity</p>
          </div>

          <button
            className="customer-icon-button"
            onClick={onClose}
            aria-label="Close customer profile"
          >
            <X size={20} />
          </button>
        </div>

        <div className="customer-detail-content">
          <div className="customer-detail-section">
            <h3><UserRound size={17} /> Personal information</h3>
            <div className="customer-detail-grid">
              <div><span>Customer ID</span><strong>{customer.customer_id}</strong></div>
              <div><span>Data source</span><strong>{customer.data_source || "—"}</strong></div>
              <div><span>Data split</span><strong>{customer.data_split || "—"}</strong></div>
              <div><span>Senior citizen</span><strong>{customer.senior_citizen || "—"}</strong></div>
              <div><span>Partner</span><strong>{customer.partner || "—"}</strong></div>
              <div><span>Dependents</span><strong>{customer.dependents || "—"}</strong></div>
            </div>
          </div>

          <div className="customer-detail-section">
            <h3><Wifi size={17} /> Subscription and services</h3>
            <div className="customer-detail-grid">
              <div><span>Tenure</span><strong>{customer.tenure_months ?? "—"} months</strong></div>
              <div><span>Contract</span><strong>{customer.contract || "—"}</strong></div>
              <div><span>Internet service</span><strong>{customer.internet_service || "—"}</strong></div>
              <div><span>Payment method</span><strong>{customer.payment_method || "—"}</strong></div>
              <div><span>Monthly charges</span><strong>{formatCurrency(customer.monthly_charges)}</strong></div>
              <div><span>Total charges</span><strong>{formatCurrency(customer.total_charges)}</strong></div>
              <div><span>Average monthly spend</span><strong>{formatCurrency(customer.avg_monthly_spend)}</strong></div>
              <div><span>Total services</span><strong>{customer.total_service_count ?? "—"}</strong></div>
            </div>
          </div>

          <div className="customer-detail-section">
            <h3><Target size={17} /> Churn information</h3>
            <div className="customer-detail-grid">
              <div>
                <span>Actual churn outcome</span>
                <strong>
                  <StatusBadge type={customer.churned ? "danger" : "success"}>
                    {customer.churned ? "Churned" : "Retained"}
                  </StatusBadge>
                </strong>
              </div>
              <div>
                <span>Model prediction</span>
                <strong>
                  {prediction.predicted_churn === null ||
                  prediction.predicted_churn === undefined
                    ? "No prediction available"
                    : prediction.predicted_churn
                      ? "Predicted churn"
                      : "Predicted retention"}
                </strong>
              </div>
              <div>
                <span>Churn probability</span>
                <strong>
                  {prediction.churn_probability == null
                    ? "—"
                    : `${(Number(prediction.churn_probability) * 100).toFixed(2)}%`}
                </strong>
              </div>
              <div><span>Model</span><strong>{prediction.model_name || "—"}</strong></div>
              <div><span>Model version</span><strong>{prediction.model_version || "—"}</strong></div>
              <div><span>Prediction date</span><strong>{formatDate(prediction.predicted_at)}</strong></div>
            </div>
          </div>

          <div className="customer-detail-section">
            <h3><Megaphone size={17} /> Campaign history</h3>
            {campaignHistory.length === 0 ? (
              <p className="customer-empty-inline">No campaign assignments found for this customer.</p>
            ) : (
              <div className="customer-campaign-list">
                {campaignHistory.map((campaign) => (
                  <article
                    className="customer-campaign-item"
                    key={campaign.assignment_id}
                  >
                    <div className="customer-campaign-heading">
                      <strong>{campaign.campaign_name || `Campaign #${campaign.campaign_id}`}</strong>
                      <StatusBadge type="neutral">{campaign.status || "Assigned"}</StatusBadge>
                    </div>
                    <div className="customer-detail-grid">
                      <div><span>Strategy</span><strong>{campaign.strategy || "—"}</strong></div>
                      <div><span>Offer ID</span><strong>{campaign.offer_id ?? "—"}</strong></div>
                      <div><span>Estimated uplift</span><strong>{campaign.estimated_uplift == null ? "—" : `${(Number(campaign.estimated_uplift) * 100).toFixed(2)}%`}</strong></div>
                      <div><span>Assignment cost</span><strong>{formatCurrency(campaign.cost_inr)}</strong></div>
                      <div><span>Expected value</span><strong>{formatCurrency(campaign.expected_value_inr)}</strong></div>
                      <div><span>Net value</span><strong>{formatCurrency(campaign.net_value_inr)}</strong></div>
                    </div>
                  </article>
                ))}
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}

export default function Customers() {
  const [customers, setCustomers] = useState([]);
  const [totalCustomers, setTotalCustomers] = useState(0);
  const [page, setPage] = useState(0);

  const [searchInput, setSearchInput] = useState("");
  const [filters, setFilters] = useState({
    search: "",
    churned: "",
    contract: "",
    internet_service: "",
  });

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selectedCustomer, setSelectedCustomer] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const loadCustomers = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const response = await getCustomers({
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
        ...filters,
      });

      setCustomers(response.data || []);
      setTotalCustomers(response.total_customers || 0);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        err.response?.data?.message ||
        err.message ||
        "Unable to load customers."
      );
    } finally {
      setLoading(false);
    }
  }, [page, filters]);

  useEffect(() => {
    loadCustomers();
  }, [loadCustomers]);

  const applyFilters = () => {
    setPage(0);
    setFilters((current) => ({
      ...current,
      search: searchInput.trim(),
    }));
  };

  const clearFilters = () => {
    setSearchInput("");
    setPage(0);
    setFilters({
      search: "",
      churned: "",
      contract: "",
      internet_service: "",
    });
  };

  const openCustomer = async (customerId) => {
    setDetailLoading(true);
    setSelectedCustomer(null);

    try {
      const response = await getCustomerById(customerId);
      setSelectedCustomer(response.data);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        err.response?.data?.message ||
        "Unable to load customer details."
      );
    } finally {
      setDetailLoading(false);
    }
  };

  const totalPages = Math.ceil(totalCustomers / PAGE_SIZE);
  const pageChurned = customers.filter((customer) => customer.churned).length;
  const pageWithPredictions = customers.filter(
    (customer) => customer.prediction?.churn_probability != null
  ).length;
  const pageWithCampaigns = customers.filter(
    (customer) => Number(customer.campaign?.campaign_count || 0) > 0
  ).length;

  return (
    <div className="customers-page">
      <div className="customers-heading">
        <div>
          <span className="customer-eyebrow">CUSTOMER MANAGEMENT</span>
          <h1>Customers</h1>
          <p>Explore customer profiles, churn outcomes, predictions, and campaign activity.</p>
        </div>

        <button className="customer-refresh-button" onClick={loadCustomers} disabled={loading}>
          <RefreshCw size={16} className={loading ? "spin" : ""} />
          Refresh
        </button>
      </div>

      <div className="customers-metrics-grid">
        <article className="customer-metric-card">
          <div className="customer-metric-icon blue"><Users size={19} /></div>
          <span>Total matching customers</span>
          <strong>{totalCustomers.toLocaleString("en-IN")}</strong>
          <small>Based on current filters</small>
        </article>

        <article className="customer-metric-card">
          <div className="customer-metric-icon red"><Target size={19} /></div>
          <span>Churned on this page</span>
          <strong>{loading ? "—" : pageChurned}</strong>
          <small>Actual churn outcomes · current page</small>
        </article>

        <article className="customer-metric-card">
          <div className="customer-metric-icon purple"><TrendingUp size={19} /></div>
          <span>Predictions available</span>
          <strong>{loading ? "—" : pageWithPredictions}</strong>
          <small>Current page</small>
        </article>

        <article className="customer-metric-card">
          <div className="customer-metric-icon green"><Megaphone size={19} /></div>
          <span>Campaign-assigned</span>
          <strong>{loading ? "—" : pageWithCampaigns}</strong>
          <small>Current page</small>
        </article>
      </div>

      <section className="customers-panel">
        <div className="customers-panel-heading">
          <div>
            <h2>Customer directory</h2>
            <p>Search by customer ID and narrow results using the filters.</p>
          </div>
          <span className="customer-result-count">
            {totalCustomers.toLocaleString("en-IN")} results
          </span>
        </div>

        <div className="customer-filter-row">
          <div className="customer-search-box">
            <Search size={17} />
            <input
              value={searchInput}
              onChange={(event) => setSearchInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") applyFilters();
              }}
              placeholder="Search customer ID..."
            />
          </div>

          <select
            value={filters.churned}
            onChange={(event) => {
              setPage(0);
              setFilters((current) => ({ ...current, churned: event.target.value }));
            }}
          >
            <option value="">All churn outcomes</option>
            <option value="true">Churned</option>
            <option value="false">Retained</option>
          </select>

          <select
            value={filters.contract}
            onChange={(event) => {
              setPage(0);
              setFilters((current) => ({ ...current, contract: event.target.value }));
            }}
          >
            <option value="">All contracts</option>
            <option value="Month-to-month">Month-to-month</option>
            <option value="One year">One year</option>
            <option value="Two year">Two year</option>
          </select>

          <select
            value={filters.internet_service}
            onChange={(event) => {
              setPage(0);
              setFilters((current) => ({ ...current, internet_service: event.target.value }));
            }}
          >
            <option value="">All internet services</option>
            <option value="DSL">DSL</option>
            <option value="Fiber optic">Fiber optic</option>
            <option value="No">No internet</option>
          </select>

          <button className="customer-apply-button" onClick={applyFilters}>
            Apply
          </button>

          <button className="customer-clear-button" onClick={clearFilters}>
            Clear
          </button>
        </div>

        {error && (
          <div className="customer-error">
            <AlertCircle size={17} />
            {error}
          </div>
        )}

        <div className="customers-table-wrapper">
          <table className="customers-table">
            <thead>
              <tr>
                <th>Customer</th>
                <th>Tenure</th>
                <th>Contract</th>
                <th>Internet</th>
                <th>Monthly charges</th>
                <th>Actual outcome</th>
                <th>Churn probability</th>
                <th>Campaigns</th>
                <th>Action</th>
              </tr>
            </thead>

            <tbody>
              {loading ? (
                <tr>
                  <td colSpan="9" className="customer-table-message">
                    <RefreshCw size={18} className="spin" />
                    Loading customers...
                  </td>
                </tr>
              ) : customers.length === 0 ? (
                <tr>
                  <td colSpan="9" className="customer-table-message">
                    No customers found. Try changing your search or filters.
                  </td>
                </tr>
              ) : (
                customers.map((customer) => {
                  const probability = customer.prediction?.churn_probability;

                  return (
                    <tr key={customer.customer_id}>
                      <td>
                        <div className="customer-name-cell">
                          <div className="customer-avatar">
                            <UserRound size={16} />
                          </div>
                          <div>
                            <strong>{customer.customer_id}</strong>
                            <small>{customer.data_source || "Customer record"}</small>
                          </div>
                        </div>
                      </td>
                      <td>{customer.tenure_months ?? "—"} months</td>
                      <td>{customer.contract || "—"}</td>
                      <td>{customer.internet_service || "—"}</td>
                      <td>{formatCurrency(customer.monthly_charges)}</td>
                      <td>
                        <StatusBadge type={customer.churned ? "danger" : "success"}>
                          {customer.churned ? "Churned" : "Retained"}
                        </StatusBadge>
                      </td>
                      <td>
                        {probability == null ? (
                          <span className="customer-muted">Not scored</span>
                        ) : (
                          <span className="customer-probability">
                            {(Number(probability) * 100).toFixed(1)}%
                          </span>
                        )}
                      </td>
                      <td>{customer.campaign?.campaign_count ?? 0}</td>
                      <td>
                        <button
                          className="customer-view-button"
                          onClick={() => openCustomer(customer.customer_id)}
                          title="View customer profile"
                        >
                          <Eye size={15} />
                          View
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        <div className="customers-pagination">
          <span>
            Showing {customers.length ? page * PAGE_SIZE + 1 : 0}–{page * PAGE_SIZE + customers.length} of {totalCustomers.toLocaleString("en-IN")}
          </span>

          <div>
            <button
              onClick={() => setPage((current) => Math.max(0, current - 1))}
              disabled={page === 0 || loading}
              aria-label="Previous page"
            >
              <ChevronLeft size={17} />
              Previous
            </button>
            <span>Page {totalPages === 0 ? 0 : page + 1} of {totalPages}</span>
            <button
              onClick={() => setPage((current) => Math.min(totalPages - 1, current + 1))}
              disabled={page >= totalPages - 1 || loading}
              aria-label="Next page"
            >
              Next
              <ChevronRight size={17} />
            </button>
          </div>
        </div>
      </section>

      {detailLoading && (
        <div className="customer-loading-overlay">
          <RefreshCw size={22} className="spin" />
          Loading customer profile...
        </div>
      )}

      {selectedCustomer && (
        <CustomerDetailModal
          customer={selectedCustomer}
          onClose={() => setSelectedCustomer(null)}
        />
      )}
    </div>
  );
}
