import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { listClaims } from "../services/claims";
import { fmtDate } from "../utils/format";

export default function Dashboard() {
  const [claims, setClaims] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    listClaims().then(setClaims).catch((e) => setError(e.message));
  }, []);

  if (error) return <p className="msg-error">Unable to load claims: {error}</p>;
  if (!claims) return <p className="muted">Loading…</p>;

  const byStatus = claims.reduce((acc, c) => ({ ...acc, [c.status]: (acc[c.status] || 0) + 1 }), {});

  return (
    <>
      <section className="card">
        <h2>📊 Overview</h2>
        <div className="row">
          <div><div className="muted">Total claims</div><b style={{ fontSize: 24 }}>{claims.length}</b></div>
          {Object.entries(byStatus).map(([s, n]) => (
            <div key={s}><div className="muted">{s}</div><b style={{ fontSize: 24 }}>{n}</b></div>
          ))}
        </div>
        <p className="muted">All model outputs are advisory. Every decision is recorded by a human adjuster.</p>
      </section>

      <section className="card">
        <h2>🕘 Latest claims</h2>
        {claims.length === 0 ? <p className="muted">No claims yet.</p> : (
          <table>
            <thead><tr><th>Claim #</th><th>Status</th><th>Created</th><th /></tr></thead>
            <tbody>
              {claims.slice(0, 5).map((c) => (
                <tr key={c.claim_id}>
                  <td><b>{c.claim_number}</b></td>
                  <td><span className="badge">{c.status}</span></td>
                  <td className="muted">{fmtDate(c.created_at)}</td>
                  <td><Link to={`/claims/${c.claim_id}`}>Open →</Link></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <p><Link to="/claims">View all claims →</Link></p>
      </section>
    </>
  );
}