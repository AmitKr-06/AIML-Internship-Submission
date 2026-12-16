import { useState } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

export default function Login() {
  const { user, signIn } = useAuth();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);
  const navigate = useNavigate();
  const from = useLocation().state?.from?.pathname || "/";

  if (user) return <Navigate to={from} replace />;

  async function onSubmit(e) {
    e.preventDefault();
    if (!username.trim() || !password) return setMsg("Enter your username and password.");
    setBusy(true);
    setMsg("Signing in…");
    try {
      await signIn(username.trim(), password);
      navigate(from, { replace: true });
    } catch (err) {
      setPassword("");
      setMsg(err.message);
      setBusy(false);
    }
  }

  return (
    <>
      <header><h1>🚗 InsureClaim Vision</h1></header>
      <main>
        <section className="card login-card">
          <h2>Sign in</h2>
          <form onSubmit={onSubmit}>
            <label htmlFor="username">Username</label>
            <input id="username" type="text" autoComplete="username" maxLength={64} autoFocus required
              value={username} onChange={(e) => setUsername(e.target.value)} />
            <label htmlFor="password">Password</label>
            <input id="password" type="password" autoComplete="current-password" maxLength={72} required
              value={password} onChange={(e) => setPassword(e.target.value)} />
            <div style={{ marginTop: 14 }}>
              <button type="submit" disabled={busy}>Sign in</button>
              <span className="muted" role="status" aria-live="polite">{msg}</span>
            </div>
          </form>
        </section>
      </main>
    </>
  );
}