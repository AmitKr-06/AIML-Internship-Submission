
import { Bell, Search } from "lucide-react";

export default function Navbar() {
  return (
    <header className="top-navbar">
      <div className="breadcrumb">
        <span>ChurnShield</span>
        <span>/</span>
        <strong>Retention Dashboard</strong>
      </div>

      <div className="navbar-actions">
        <button className="icon-button" aria-label="Search">
          <Search size={19} />
        </button>

        <button className="icon-button" aria-label="Notifications">
          <Bell size={19} />
        </button>

        <div className="profile-avatar">CS</div>
      </div>
    </header>
  );
}
