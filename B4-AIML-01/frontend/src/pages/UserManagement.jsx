import { useCallback, useEffect, useState } from "react";
import { useAuth } from "../context/AuthContext";
import { createUser, listUsers, setUserActive } from "../services/users";
import { fmtDate } from "../utils/format";

export default function UserManagement() {
  const { user: me } = useAuth();
  const [users, setUsers] = useState(null);
  const [error, setError] = useState("");
  const [f, setF] = useState({ username: "", password: "", role: "adjuster" });
  const [msg, setMsg] = useState({ text: "", error: false });
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try { setUsers(await listUsers()); setError(""); }
    catch (e) { setError(e.message); }
  }, []);

  useEffect(() => { load(); }, [load]);

  async function onCreate(e) {
    e.preventDefault();
    if (f.password.length < 12) return setMsg({ text: "Password must be at least 12 characters.", error: true });
    setBusy(true);
    setMsg({ text: "Creating user…", error: false });
    try {
      await createUser(f.username.trim(), f.password, f.role);
      setF({ username: "", password: "", role: "adjuster" });
      setMsg({ text: "User created.", error: false });
      await load();
    } catch (err) {
      setMsg({ text: `Unable to create user: ${err.message}`, error: true });
    } finally {
      setBusy(false);
    }
  }

  async function toggle(u) {
    try { await setUserActive(u.user_id, !u.is_active); await load(); }
    catch (err) { setMsg({ text: err.message, error: true }); }
  }

  return (
    <>
      <section className="card">
        <h2>👤 Create user</h2>
        <p className="muted">Admin accounts cannot be created here. Passwords are never shown or stored in the browser.</p>
        <form onSubmit={onCreate}>
          <div className="row">
            <div>
              <label htmlFor="newUsername">Username *</label>
              <input id="newUsername" type="text" maxLength={64} autoComplete="off" required
                placeholder="3–64 chars: letters, digits, . _ -"
                value={f.username} onChange={(e) => setF({ ...f, username: e.target.value })} />
            </div>
            <div>
              <label htmlFor="newPassword">Password * (min 12)</label>
              <input id="newPassword" type="password" maxLength={72} autoComplete="new-password" required
                value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} />
            </div>
            <div>
              <label htmlFor="newRole">Role *</label>
              <select id="newRole" value={f.role} onChange={(e) => setF({ ...f, role: e.target.value })}>
                <option value="adjuster">Adjuster</option>
                <option value="viewer">Viewer</option>
              </select>
            </div>
          </div>
          <div style={{ marginTop: 12 }}>
            <button type="submit" disabled={busy}>Create user</button>
            <span className={msg.error ? "msg-error" : "muted"} role="status" aria-live="polite">{msg.text}</span>
          </div>
        </form>
      </section>

      <section className="card">
        <h2>Accounts</h2>
        {error && <p className="msg-error">Unable to load users: {error}</p>}
        {!users && !error && <p className="muted">Loading…</p>}
        {users && (
          <div style={{ overflowX: "auto" }}>
            <table>
              <thead><tr><th>Username</th><th>Role</th><th>Status</th><th>Created</th><th>Action</th></tr></thead>
              <tbody>
                {users.map((u) => (
                  <tr key={u.user_id}>
                    <td><b>{u.username}</b></td>
                    <td><span className="badge">{u.role}</span></td>
                    <td><span className={`badge ${u.is_active ? "ok" : "err"}`}>{u.is_active ? "active" : "inactive"}</span></td>
                    <td className="muted">{fmtDate(u.created_at)}</td>
                    <td>
                      <button type="button" className={u.is_active ? "danger" : "secondary"}
                        disabled={u.user_id === me.userId} onClick={() => toggle(u)}>
                        {u.is_active ? "Deactivate" : "Activate"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}