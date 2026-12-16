import DamageViewer from "../components/DamageViewer";
import { imageFilePath } from "../services/claims";
import { fmtDate, inr } from "../utils/format";

export const GRADCAM_DISCLAIMER = "Regions that influenced the classifier; not a damage location.";

// ADJUST: I have not seen src/schemas/assessment.py, so Grad-CAM and classification keys are best guesses.
// Nothing is drawn unless the API actually returns it.
function gradcamSrc(result) {
  const g = result?.classification?.gradcam ?? result?.gradcam ?? null;
  if (typeof g === "string" && g) return g.startsWith("data:") ? g : `data:image/png;base64,${g}`;
  return null;
}

export default function Assessment({ claimId, a }) {
  const result = a.result || {};

  if (result.status === "error") {
    return <p className="msg-error">This assessment failed: {result.message || "unknown error"}</p>;
  }

  const severity = result.severity_assessment || {};
  const gate = result.gate || {};
  const cost = severity.cost_estimate?.plain || {};
  const detections = severity.detections || [];
  const classification = result.classification ?? null;
  const gradcam = gradcamSrc(result);
  const versions = result.model_versions || a.model_versions || null;

  return (
    <div>
      <div className="muted">
        Assessment <code>{a.assessment_id}</code> • {fmtDate(a.created_at)}{" "}
        <span className="badge warn">ML advisory only</span>
      </div>

      <div className="row" style={{ marginTop: 8 }}>
        <div className="card" style={{ margin: 0 }}><div className="muted">Gate outcome</div><b>{gate.outcome || "—"}</b></div>
        <div className="card" style={{ margin: 0 }}>
          <div className="muted">Severity</div><b>{severity.severity_class || "—"}</b>
          <div className="muted">tier: {severity.triage_tier || "—"}</div>
        </div>
        <div className="card" style={{ margin: 0 }}><div className="muted">Risk score</div><b>{severity.risk_score ?? "—"}</b></div>
        <div className="card" style={{ margin: 0 }}>
          <div className="muted">Illustrative repair cost</div><b>{inr(cost.low)} – {inr(cost.high)}</b>
        </div>
      </div>

      <h4>Detected damage (YOLO)</h4>
      <DamageViewer imagePath={imageFilePath(claimId, a.image_id)} detections={detections} />
      {detections.length > 0 && (
        <table>
          <thead><tr><th>Class</th><th>Confidence</th></tr></thead>
          <tbody>
            {detections.map((d, i) => (
              <tr key={i}><td>{d.class}</td><td>{Number.isFinite(Number(d.confidence)) ? `${(Number(d.confidence) * 100).toFixed(1)}%` : "—"}</td></tr>
            ))}
          </tbody>
        </table>
      )}

      {classification && (
        <>
          <h4>Classifier output (model classification, not detected damage)</h4>
          <pre>{JSON.stringify(typeof classification === "object" ? { ...classification, gradcam: undefined } : classification, null, 2)}</pre>
        </>
      )}

      {gradcam && (
        <figure>
          <img src={gradcam} alt="Grad-CAM" style={{ maxWidth: "100%" }} />
          <figcaption className="muted">{GRADCAM_DISCLAIMER}</figcaption>
        </figure>
      )}

      {versions && (
        <details>
          <summary>Model versions</summary>
          <pre>{JSON.stringify(versions, null, 2)}</pre>
        </details>
      )}

      <details>
        <summary>View complete assessment response</summary>
        <pre>{JSON.stringify(result, null, 2)}</pre>
      </details>
    </div>
  );
}