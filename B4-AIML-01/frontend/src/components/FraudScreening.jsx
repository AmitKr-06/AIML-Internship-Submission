import { useCallback, useEffect, useState } from "react";
import { createFraudScreening, listFraudScreenings } from "../services/assessments";
import { fmtDate } from "../utils/format";

export const FRAUD_LIMITATION =
  "The fraud model is based on historical 1994–1996 data. Its output is for investigation prioritisation only, is not proof of fraud and must not be used for automatic claim rejection.";

const OPTIONS = {
  Month: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
  WeekOfMonth: ["1", "2", "3", "4", "5"],
  Make: ["Acura", "BMW", "Chevrolet", "Dodge", "Ferrari", "Ford", "Honda", "Jaguar", "Lexus", "Mazda",
    "Mercedes", "Mercury", "Nissan", "Pontiac", "Porsche", "Saab", "Saturn", "Toyota", "VW"],
  Fault: ["Policy Holder", "Third Party"],
  PolicyType: ["Sedan - All Perils", "Sedan - Collision", "Sedan - Liability", "Sport - All Perils",
    "Sport - Collision", "Sport - Liability", "Utility - All Perils", "Utility - Collision", "Utility - Liability"],
  Deductible: ["300", "400", "500", "700"],
  AgeOfPolicyHolder: ["16 to 17", "18 to 20", "21 to 25", "26 to 30", "31 to 35", "36 to 40", "41 to 50", "51 to 65", "over 65"],
  AddressChange_Claim: ["1 year", "2 to 3 years", "4 to 8 years", "no change", "under 6 months"],
  AgeOfVehicle: ["new", "2 years", "3 years", "4 years", "5 years", "6 years", "7 years", "more than 7"],
};

const LABELS = {
  Month: "Month", WeekOfMonth: "Week of month", Make: "Vehicle make", Fault: "Fault",
  PolicyType: "Policy type", Deductible: "Deductible", AgeOfPolicyHolder: "Age of policyholder",
  AddressChange_Claim: "Time since address change", AgeOfVehicle: "Age of vehicle",
};

const EMPTY = Object.fromEntries(Object.keys(OPTIONS).map((k) => [k, ""]));

function ResultCard({ s }) {
  const p = Number(s.fraud_probability);
  return (
    <div style={{ border: "1px solid #eef2f7", borderRadius: 8, padding: 10, margin: "6px 0" }}>
      <div className="row">
        <div><div className="muted">Fraud probability</div><b>{Number.isFinite(p) ? `${(p * 100).toFixed(2)}%` : "Unavailable"}</b></div>
        <div><div className="muted">Priority band</div><b>{s.priority_band || "—"}</b></div>
        <div><div className="muted">Investigation required</div><b>{s.investigation_required ? "Yes" : "No"}</b></div>
        <div><div className="muted">Threshold</div><b>{s.decision_threshold}</b> <span className="muted">({s.threshold_status})</span></div>
      </div>
      <p className="muted">
        Dataset period: {s.dataset_period || "—"} • Human review required: {s.human_review_required ? "Yes" : "No"} •
        Automatic rejection: {s.automatic_rejection ? "Yes" : "No"}
        {s.created_at && ` • ${fmtDate(s.created_at)}`}
      </p>
    </div>
  );
}

export default function FraudScreening({ claimId, canWrite }) {
  const [f, setF] = useState(EMPTY);
  const [history, setHistory] = useState([]);
  const [msg, setMsg] = useState({ text: "", error: false });
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try { setHistory(await listFraudScreenings(claimId)); }
    catch (e) { setMsg({ text: `Unable to load fraud history: ${e.message}`, error: true }); }
  }, [claimId]);

  useEffect(() => { load(); }, [load]);

  async function onSubmit(e) {
    e.preventDefault();
    if (Object.values(f).some((v) => v === "")) {
      return setMsg({ text: "Complete all required fraud-screening fields.", error: true });
    }
    setBusy(true);
    setMsg({ text: "Running fraud screening…", error: false });
    try {
      await createFraudScreening(claimId, { ...f, WeekOfMonth: Number(f.WeekOfMonth) });
      setMsg({ text: "Fraud screening saved. Adjuster investigation remains a human decision.", error: false });
      await load();
    } catch (err) {
      setMsg({ text: `Fraud screening failed: ${err.message}`, error: true });
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card">
      <h2>🔎 Fraud-risk screening</h2>
      <p className="notice">{FRAUD_LIMITATION}</p>

      <form onSubmit={onSubmit} aria-label="Fraud screening form">
        <div className="row">
          {Object.keys(OPTIONS).map((k) => (
            <div key={k}>
              <label htmlFor={`fraud-${k}`}>{LABELS[k]} *</label>
              <select id={`fraud-${k}`} value={f[k]} disabled={!canWrite}
                onChange={(e) => setF({ ...f, [k]: e.target.value })}>
                <option value="">Select</option>
                {OPTIONS[k].map((o) => <option key={o}>{o}</option>)}
              </select>
            </div>
          ))}
        </div>
        <p className="muted">These fields must reflect the actual claim and policy records. Do not guess missing values.</p>
        <button type="submit" disabled={!canWrite || busy}>Run fraud screening</button>
        <span className={msg.error ? "msg-error" : "muted"} role="status" aria-live="polite">
          {!canWrite ? "Read-only access: your role cannot do this." : msg.text}
        </span>
      </form>

      <h3 style={{ marginTop: 16 }}>Fraud-screening history</h3>
      {history.length === 0
        ? <p className="muted">No fraud-screening history recorded for this claim.</p>
        : history.map((s) => <ResultCard key={s.screening_id} s={s} />)}
    </section>
  );
}