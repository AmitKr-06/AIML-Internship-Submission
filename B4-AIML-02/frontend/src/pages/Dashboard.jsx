
import { useEffect, useState } from "react";
import {
  Activity,
  Users,
  Megaphone,
  IndianRupee,
  FlaskConical,
  RefreshCw,
} from "lucide-react";

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  PieChart,
  Pie,
  Cell,
} from "recharts";

import StatCard from "../components/StatCard";
import { getDashboardData } from "../services/api";
import "../styles/dashboard.css";

const formatCurrency = (value) =>
  new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(value || 0);

export default function Dashboard() {
  const [dashboard, setDashboard] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadDashboard = async () => {
    try {
      setLoading(true);
      setError("");

      const data = await getDashboardData();
      setDashboard(data);
    } catch (err) {
      console.error("Dashboard API error:", err);
      setError(
        "Unable to load dashboard data. Check whether the backend is running."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDashboard();
  }, []);

  if (loading) {
    return (
      <div className="page-container dashboard-loading">
        <RefreshCw className="loading-icon" size={25} />
        <p>Loading dashboard data...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="page-container">
        <div className="dashboard-error">
          <Activity size={25} />
          <h2>Dashboard unavailable</h2>
          <p>{error}</p>
          <button onClick={loadDashboard}>Try again</button>
        </div>
      </div>
    );
  }

  const campaigns = dashboard.campaigns;
  const experiments = dashboard.experiments;

  const totalAssigned = campaigns.reduce(
    (sum, campaign) =>
      sum + (campaign.performance?.assigned_customers || 0),
    0
  );

  const totalSpend = campaigns.reduce(
    (sum, campaign) =>
      sum + (campaign.performance?.total_cost_inr || 0),
    0
  );

  const totalParticipants = experiments.reduce(
    (sum, experiment) =>
      sum + (experiment.participant_count || 0),
    0
  );

  const campaignChartData = campaigns.map((campaign) => ({
    name: campaign.campaign_name.replace(" Campaign", ""),
    assigned: campaign.performance?.assigned_customers || 0,
  }));

  const strategyCounts = experiments.reduce((result, experiment) => {
    const strategy = experiment.strategy || "Other";
    result[strategy] = (result[strategy] || 0) + 1;
    return result;
  }, {});

  const experimentChartData = Object.entries(strategyCounts).map(
    ([name, value]) => ({ name, value })
  );

  const chartColors = [
    "#4f46e5",
    "#06b6d4",
    "#f59e0b",
    "#10b981",
    "#ec4899",
    "#8b5cf6",
  ];

  return (
    <div className="page-container dashboard-page">
      <div className="dashboard-header">
        <div>
          <h1>Dashboard Overview</h1>
          <p>
            Monitor customer churn and retention performance.
          </p>
        </div>

        <button className="refresh-button" onClick={loadDashboard}>
          <RefreshCw size={16} />
          Refresh
        </button>
      </div>

      <div className="data-notice">
        <Activity size={17} />
        <span>
          API connected. Campaign and experiment figures are based on
          synthetic data and estimated business outcomes.
        </span>
      </div>

      <div className="stats-grid">
        <StatCard
          title="Total Campaigns"
          value={campaigns.length}
          subtitle="Campaigns in database"
          icon={Megaphone}
          tone="purple"
        />

        <StatCard
          title="Assigned Customers"
          value={totalAssigned.toLocaleString("en-IN")}
          subtitle="Across all campaigns"
          icon={Users}
          tone="blue"
        />

        <StatCard
          title="Campaign Spend"
          value={formatCurrency(totalSpend)}
          subtitle="Estimated campaign cost"
          icon={IndianRupee}
          tone="orange"
        />

        <StatCard
          title="Experiments"
          value={dashboard.experimentCount}
          subtitle={`${totalParticipants.toLocaleString("en-IN")} participants`}
          icon={FlaskConical}
          tone="green"
        />
      </div>

      <div className="charts-grid">
        <section className="dashboard-panel">
          <div className="panel-heading">
            <div>
              <h2>Campaign Assignments</h2>
              <p>Customers assigned to each campaign</p>
            </div>
          </div>

          <div className="chart-container">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={campaignChartData}
                margin={{ top: 10, right: 10, left: 0, bottom: 45 }}
              >
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="name"
                  angle={-15}
                  textAnchor="end"
                  interval={0}
                  tick={{ fontSize: 11 }}
                />
                <YAxis allowDecimals={false} />
                <Tooltip />
                <Bar
                  dataKey="assigned"
                  name="Assigned customers"
                  fill="#4f46e5"
                  radius={[6, 6, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="dashboard-panel">
          <div className="panel-heading">
            <div>
              <h2>Experiment Strategies</h2>
              <p>Distribution of registered experiments</p>
            </div>
          </div>

          <div className="chart-container pie-chart-container">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={experimentChartData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="45%"
                  outerRadius={105}
                  innerRadius={58}
                  paddingAngle={3}
                >
                  {experimentChartData.map((entry, index) => (
                    <Cell
                      key={entry.name}
                      fill={chartColors[index % chartColors.length]}
                    />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          </div>

          <div className="strategy-legend">
            {experimentChartData.map((item, index) => (
              <div className="legend-item" key={item.name}>
                <span
                  className="legend-dot"
                  style={{
                    backgroundColor:
                      chartColors[index % chartColors.length],
                  }}
                />
                <span>{item.name}</span>
                <strong>{item.value}</strong>
              </div>
            ))}
          </div>
        </section>
      </div>

      <section className="dashboard-panel campaigns-panel">
        <div className="panel-heading">
          <div>
            <h2>Campaign Performance</h2>
            <p>Performance figures retrieved from PostgreSQL</p>
          </div>
        </div>

        <div className="table-wrapper">
          <table className="campaign-table">
            <thead>
              <tr>
                <th>Campaign</th>
                <th>Status</th>
                <th>Assigned</th>
                <th>Estimated Uplift</th>
                <th>Campaign Spend</th>
                <th>Net Estimated Value</th>
              </tr>
            </thead>

            <tbody>
              {campaigns.map((campaign) => {
                const performance = campaign.performance || {};

                return (
                  <tr key={campaign.campaign_id}>
                    <td className="campaign-name">
                      {campaign.campaign_name}
                    </td>
                    <td>
                      <span className="status-badge">
                        {campaign.status}
                      </span>
                    </td>
                    <td>
                      {performance.assigned_customers ?? 0}
                    </td>
                    <td>
                      {performance.avg_estimated_uplift == null
                        ? "—"
                        : `${(
                            performance.avg_estimated_uplift * 100
                          ).toFixed(2)}%`}
                    </td>
                    <td>
                      {formatCurrency(performance.total_cost_inr)}
                    </td>
                    <td>
                      {formatCurrency(performance.total_net_value_inr)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <p className="dashboard-footnote">
        Note: These campaign and experiment metrics are synthetic
        estimates. They do not represent measured real-world retention
        or customer behavior.
      </p>
    </div>
  );
}
