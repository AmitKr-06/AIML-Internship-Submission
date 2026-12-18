
import {
  LayoutDashboard,
  BrainCircuit,
  TrendingUp,
  Megaphone,
  ChartNoAxesCombined,
  FlaskConical,
  Users,
  ShieldCheck,
} from "lucide-react";

import { NavLink } from "react-router-dom";

const navigation = [
  {
    title: "OVERVIEW",
    items: [
      { name: "Dashboard", path: "/", icon: LayoutDashboard },
    ],
  },
  {
    title: "PREDICTION",
    items: [
      { name: "Churn Prediction", path: "/churn", icon: BrainCircuit },
      { name: "Uplift Prediction", path: "/uplift", icon: TrendingUp },
    ],
  },
  {
    title: "RETENTION",
    items: [
      { name: "Campaign Optimization", path: "/campaigns/optimize", icon: Megaphone },
      { name: "Campaign Results", path: "/campaigns/results", icon: ChartNoAxesCombined },
    ],
  },
  {
    title: "EXPERIMENTS",
    items: [
      { name: "Experiments", path: "/experiments", icon: FlaskConical },
      { name: "Customers", path: "/customers", icon: Users },
    ],
  },
];

export default function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-icon">
          <ShieldCheck size={23} />
        </div>

        <div>
          <h2>ChurnShield</h2>
          <span>Retention Intelligence</span>
        </div>
      </div>

      <nav className="sidebar-navigation">
        {navigation.map((section) => (
          <div className="nav-section" key={section.title}>
            <p className="nav-section-title">{section.title}</p>

            {section.items.map((item) => {
              const Icon = item.icon;

              return (
                <NavLink
                  key={item.path}
                  to={item.path}
                  end={item.path === "/"}
                  className={({ isActive }) =>
                    `nav-link ${isActive ? "active" : ""}`
                  }
                >
                  <Icon size={18} strokeWidth={1.8} />
                  <span>{item.name}</span>
                </NavLink>
              );
            })}
          </div>
        ))}
      </nav>

      <div className="sidebar-footer">
        <div className="status-dot" />
        <span>System operational</span>
      </div>
    </aside>
  );
}
