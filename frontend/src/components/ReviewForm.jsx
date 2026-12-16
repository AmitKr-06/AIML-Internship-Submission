import { useState } from "react";
import { submitReview } from "../services/assessments";

const EMPTY = { decision: "approve", severity: "", low: "", high: "", reason: "", comments: "" };

export default function ReviewForm({ assessmentId, disabled, onSaved }) {
  const [f, setF] = useState(EMPTY);
  const [msg, setMsg] = useState({ text: "", error: false });
  const [busy, setBusy] = useState(false);
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value });

  function validate() {
    const low = f.low.trim() === "" ? null : Number(f.low);
    const high = f.high.trim() === "" ? null : Number(f.high);
    if ((low !== null && (!Number.isSafeInteger(low) || low < 0)) ||
        (high !== null && (!Number.isSafeInteger(high) || high < 0)))
      return { error: "Override costs must be non-negative whole numbers." };
    if (low !== null && high !== null && low > high)
      return { error: "Override low cost cannot exceed override high cost." };
    const severity = f.severity || null;
    const reason = f.reason.trim() || null;
    const hasOverride = severity !== null || low !== null || high !== null;
    if (hasOverride && !reason) return { error: "Provide an override reason when changing model values." };
    if (!hasOverride && reason) return { error: "An override reason requires at least one override value." };
    return {
      body: {
        decision: f.decision,
        comments: f.comments.trim() || null,
        override_severity: severity,
        override_cost_low_inr: low,
        override_cost_high_inr: high,
        override_reason: reason,
      },
    };
  }

  async function onSubmit(e) {
    e.preventDefault();
    if (!assessmentId) return setMsg({ text: "Run an assessment before submitting a review.", error: true });
    const { body, error } = validate();
    if (error) return setMsg({ text: error, error: true });

    setBusy(true);
    setMsg({ text: "Saving review…", error: false });
    try {
      await submitReview(assessmentId, body);
      setF(EMPTY);
      setMsg({ text: "Review saved successfully.", error: false });
      onSaved?.();
    } catch (err) {
      setMsg({ text: `Unable to save review: ${err.message}`, error: true });
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={onSubmit} aria-label="Adjuster review form">
      <div className="row">
        <div>
          <label htmlFor="decision">Decision *</label>
          <select id="decision" value={f.decision} onChange={set("decision")} disabled={disabled}>
            <option value="approve">Approve</option>
            <option value="reject">Reject</option>
            <option value="escalate">Escalate</option>
            <option value="request_more_info">Request more information</option>
          </select>
        </div>
        <div>
          <label htmlFor="overrideSeverity">Override severity</label>
          <select id="overrideSeverity" value={f.severity} onChange={set("severity")} disabled={disabled}>
            <option value="">No override</option>
            <option value="minor">Minor</option>
            <option value="moderate">Moderate</option>
            <option value="severe">Severe</option>
          </select>
        </div>
        <div>
          <label htmlFor="overrideLow">Override cost low (₹)</label>
          <input id="overrideLow" type="number" min="0" step="1" value={f.low} onChange={set("low")} disabled={disabled} />
        </div>
        <div>
          <label htmlFor="overrideHigh">Override cost high (₹)</label>
          <input id="overrideHigh" type="number" min="0" step="1" value={f.high} onChange={set("high")} disabled={disabled} />
        </div>
      </div>

      <label htmlFor="overrideReason">Override reason (required when overriding)</label>
      <textarea id="overrideReason" rows={2} maxLength={2000} value={f.reason} onChange={set("reason")} disabled={disabled} />

      <label htmlFor="comments">Comments</label>
      <textarea id="comments" rows={2} maxLength={2000} value={f.comments} onChange={set("comments")} disabled={disabled} />

      <div style={{ marginTop: 12 }}>
        <button type="submit" disabled={disabled || busy}>Submit review</button>
        <span className={msg.error ? "msg-error" : "muted"} role="status" aria-live="polite">{msg.text}</span>
      </div>
    </form>
  );
}