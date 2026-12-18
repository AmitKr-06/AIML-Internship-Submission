
import { ArrowUpRight } from "lucide-react";

export default function StatCard({
  title,
  value,
  subtitle,
  icon: Icon,
  tone = "purple",
}) {
  return (
    <div className="stat-card">
      <div className={`stat-icon ${tone}`}>
        <Icon size={21} />
      </div>

      <div className="stat-content">
        <p className="stat-title">{title}</p>
        <h2>{value}</h2>
        <div className="stat-subtitle">
          <ArrowUpRight size={14} />
          <span>{subtitle}</span>
        </div>
      </div>
    </div>
  );
}
