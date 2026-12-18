import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { createClaim, listClaims } from "../services/claims";
import { fmtDate } from "../utils/format";

export default function Claims() {
  const { canWrite } = useAuth();
  const [claims, setClaims] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [claimNumber, setClaimNumber] = useState("");
  const [customerRef, setCustomerRef] = useState("");
  const [msg, setMsg] = useState({ text: "", error: false, openId: null });
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    setLoadError("");
    try { setClaims(await listClaims()); }
    catch (e) { setLoadError(e.message); }
  }, []);

  useEffect(() => { load(); }, [load]);

  async function onCreate(e) {
    e.preventDefault();
    if (!claimNumber.trim()) return setMsg({ text: "Claim number is required.", error: true });
    setBusy(true);
    setMsg({ text: "Creating claim…", error: false });
    try {
      const claim = await createClaim(claimNumber.trim(), customerRef.trim() || null);
      setClaimNumber("");
      setCustomerRef("");
      setMsg({ text: "Claim created successfully.", error: false, openId: claim.claim_id });
      await load();
    } catch (err) {
      setMsg({ text: `Unable to create claim: ${err.message}`, error: true });
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <section className="card">
        <h2>➕ New claim</h2>
        <form onSubmit={onCreate}>
          <div className="row">
            <div>
              <label htmlFor="claimNumber">Claim number *</label>
              <input id="claimNumber" type="text" maxLength={64} autoComplete="off" placeholder="CLM-2026-0001"
                value={claimNumber} onChange={(e) => setClaimNumber(e.target.value)} disabled={!canWrite} />
            </div>
            <div>
              <label htmlFor="customerRef">Customer reference (optional)</label>
              <input id="customerRef" type="text" maxLength={64} autoComplete="off" placeholder="CUST-REF-123"
                value={customerRef} onChange={(e) => setCustomerRef(e.target.value)} disabled={!canWrite} />
            </div>
          </div>
          <div style={{ marginTop: 14 }}>
            <button type="submit" disabled={!canWrite || busy}>Create claim</button>
            <span className={msg.error ? "msg-error" : "muted"} role="status" aria-live="polite">
              {!canWrite ? "Read-only access: your role cannot create claims." : msg.text}
              {canWrite && msg.openId && <> <Link to={`/claims/${msg.openId}`}>Open claim →</Link></>}
            </span>
          </div>
        </form>
      </section>

      <section className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h2 style={{ margin: 0 }}>📋 Claims</h2>
          <button type="button" className="secondary" onClick={load}>↻ Refresh</button>
        </div>
        {loadError && <p className="msg-error">Unable to load claims: {loadError}</p>}
        {!claims && !loadError && <p className="muted">Loading claims…</p>}
        {claims && claims.length === 0 && <p className="muted">No claims yet. Create one above to get started.</p>}
        {claims && claims.length > 0 && (
          <div style={{ overflowX: "auto" }}>
            <table>
              <thead><tr><th>Claim #</th><th>Customer ref</th><th>Status</th><th>Created</th><th>Action</th></tr></thead>
              <tbody>
                {claims.map((c) => (
                  <tr key={c.claim_id}>
                    <td><b>{c.claim_number}</b><div className="muted">{c.claim_id.slice(0, 8)}…</div></td>
                    <td>{c.customer_reference || "—"}</td>
                    <td><span className="badge">{c.status}</span></td>
                    <td className="muted">{fmtDate(c.created_at)}</td>
                    <td><Link to={`/claims/${c.claim_id}`}>Open →</Link></td>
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