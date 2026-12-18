import { Link, NavLink, Outlet, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

export default function Layout() {
  const { user, isAdmin, signOut } = useAuth();
  const navigate = useNavigate();

  return (
    <>
      <header>
        <h1><Link to="/" style={{ color: "white", textDecoration: "none" }}>🚗 InsureClaim Vision</Link></h1>
        <nav aria-label="Main navigation">
          <NavLink to="/" end>Dashboard</NavLink>
          <NavLink to="/claims">Claims</NavLink>
          {isAdmin && <NavLink to="/users">Users</NavLink>}
          <a href="/docs" target="_blank" rel="noopener noreferrer">API Docs</a>
          <span style={{ marginLeft: 16 }}>
            Signed in: {user.username}{user.role ? ` (${user.role})` : ""}
          </span>
          <a
            href="#logout"
            onClick={(e) => { e.preventDefault(); signOut(); navigate("/login", { replace: true }); }}
          >
            Sign out
          </a>
        </nav>
      </header>
      <main><Outlet /></main>
    </>
  );
}