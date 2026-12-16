import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import FraudScreening from "../components/FraudScreening";
import ReviewForm from "../components/ReviewForm";
import SecureImage from "../components/SecureImage";
import { getClaim, imageFilePath, uploadImage } from "../services/claims";
import { listAssessments, listReviews, runAssessment } from "../services/assessments";
import { fmtDate } from "../utils/format";
import Assessment from "./Assessment";

export default function ClaimDetails() {
  const { id } = useParams();
  const { canWrite } = useAuth();

  const [claim, setClaim] = useState(null);
  const [claimError, setClaimError] = useState("");
  const [assessments, setAssessments] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [reviews, setReviews] = useState([]);
  const [imageChoice, setImageChoice] = useState("");
  const [file, setFile] = useState(null);
  const [uploadMsg, setUploadMsg] = useState({ text: "", error: false });
  const [assessMsg, setAssessMsg] = useState({ text: "", error: false });
  const [busy, setBusy] = useState(false);

  const loadClaim = useCallback(async () => {
    try { setClaim(await getClaim(id)); setClaimError(""); }
    catch (e) { setClaimError(e.message); }
  }, [id]);

  const loadAssessments = useCallback(async () => {
    try {
      const list = await listAssessments(id);
      setAssessments(list);
      setSelectedId((cur) => (cur && list.some((a) => a.assessment_id === cur) ? cur : list[0]?.assessment_id ?? null));
    } catch (e) {
      setAssessMsg({ text: e.message, error: true });
    }
  }, [id]);

  const loadReviews = useCallback(async () => {
    if (!selectedId) return setReviews([]);
    try { setReviews(await listReviews(selectedId)); }
    catch { setReviews([]); }
  }, [selectedId]);

  useEffect(() => { loadClaim(); loadAssessments(); }, [loadClaim, loadAssessments]);
  useEffect(() => { loadReviews(); }, [loadReviews]);

  async function onUpload(e) {
    e.preventDefault();
    if (!file) return setUploadMsg({ text: "Select an image first.", error: true });
    setBusy(true);
    setUploadMsg({ text: "Uploading…", error: false });
    try {
      await uploadImage(id, file);
      setFile(null);
      e.target.reset();
      setUploadMsg({ text: "Image uploaded successfully.", error: false });
      await loadClaim();
    } catch (err) {
      setUploadMsg({ text: `Upload failed: ${err.message}`, error: true });
    } finally {
      setBusy(false);
    }
  }

  async function onAssess() {
    setBusy(true);
    setAssessMsg({ text: "Running assessment…", error: false });
    try {
      const rec = await runAssessment(id, imageChoice);
      setSelectedId(rec.assessment_id);
      setAssessMsg({ text: "Assessment completed.", error: false });
      await loadAssessments();
    } catch (err) {
      setAssessMsg({ text: `Assessment failed: ${err.message}`, error: true });
    } finally {
      setBusy(false);
    }
  }

  if (claimError) return <p className="msg-error">Unable to load claim: {claimError}</p>;
  if (!claim) return <p className="muted">Loading claim…</p>;

  const images = claim.images || [];
  const selected = assessments.find((a) => a.assessment_id === selectedId);
  const readOnly = "Read-only access: your role cannot do this.";

  return (
    <>
      <p><Link to="/claims">← Back to claims</Link></p>

      <section className="card">
        <h2 style={{ margin: "0 0 8px" }}>{claim.claim_number}</h2>
        <div className="muted">Claim ID: <code>{claim.claim_id}</code></div>
        <div className="muted">Customer ref: {claim.customer_reference || "—"}</div>
        <div className="muted">Status: <span className="badge">{claim.status}</span> • Created: {fmtDate(claim.created_at)}</div>
      </section>

      <section className="card">
        <h2>📤 Upload image</h2>
        <form onSubmit={onUpload}>
          <input type="file" accept="image/jpeg,image/png,image/webp,image/bmp" disabled={!canWrite}
            onChange={(e) => setFile(e.target.files[0] || null)} />
          <div style={{ marginTop: 10 }}>
            <button type="submit" disabled={!canWrite || busy}>Upload</button>
            <span className={uploadMsg.error ? "msg-error" : "muted"} role="status" aria-live="polite">
              {!canWrite ? readOnly : uploadMsg.text}
            </span>
          </div>
        </form>

        {images.length === 0 ? <p className="muted">No images uploaded yet.</p> : images.map((im) => (
          <div key={im.image_id} className="image-item">
            <SecureImage path={imageFilePath(claim.claim_id, im.image_id)} alt={im.original_filename} className="thumb" />
            <div>
              <b>{im.original_filename}</b>{" "}
              <span className="muted">({im.file_bytes} bytes, {im.width ?? "?"} × {im.height ?? "?"})</span>
              <div className="muted" style={{ fontSize: 12 }}>
                ID: <code>{im.image_id}</code> • SHA-256: <code>{String(im.sha256).slice(0, 16)}…</code> • {fmtDate(im.uploaded_at)}
              </div>
            </div>
          </div>
        ))}
      </section>

      <section className="card">
        <h2>🧠 Damage assessment</h2>
        <p className="muted">
          Runs the AI pipeline on the latest uploaded image, or on a selected image. Results are advisory and require adjuster review.
        </p>
        <label htmlFor="imageSelect">Image</label>
        <select id="imageSelect" value={imageChoice} onChange={(e) => setImageChoice(e.target.value)} disabled={!canWrite}>
          <option value="">Latest uploaded image</option>
          {images.map((im) => (
            <option key={im.image_id} value={im.image_id}>{im.original_filename} ({im.image_id.slice(0, 8)}…)</option>
          ))}
        </select>
        <div style={{ marginTop: 10 }}>
          <button type="button" onClick={onAssess} disabled={!canWrite || busy || images.length === 0}>Run assessment</button>
          <span className={assessMsg.error ? "msg-error" : "muted"} role="status" aria-live="polite">
            {!canWrite ? readOnly : assessMsg.text}
          </span>
        </div>

        <h3 style={{ marginTop: 16 }}>Assessment history</h3>
        {assessments.length === 0 ? <p className="muted">No assessments yet.</p> : (
          <>
            <label htmlFor="assessmentSelect">Show assessment</label>
            <select id="assessmentSelect" value={selectedId || ""} onChange={(e) => setSelectedId(e.target.value)}>
              {assessments.map((a, i) => (
                <option key={a.assessment_id} value={a.assessment_id}>
                  {i === 0 ? "Latest — " : ""}{fmtDate(a.created_at)} ({a.assessment_id.slice(0, 8)}…)
                </option>
              ))}
            </select>
            {selected && <div style={{ marginTop: 12 }}><Assessment claimId={claim.claim_id} a={selected} /></div>}
          </>
        )}
      </section>

      <FraudScreening claimId={claim.claim_id} canWrite={canWrite} />

      <section className="card">
        <h2>🧑‍⚖️ Adjuster review</h2>
        <p className="muted">
          The ML assessment above is advisory. The decision recorded here is the human adjuster's final decision for the selected assessment.
          Model outputs never decide a claim automatically.
        </p>
        {!selected && <p className="muted">Run an assessment before submitting a review.</p>}
        <ReviewForm assessmentId={selected?.assessment_id} disabled={!canWrite || !selected} onSaved={loadReviews} />
        {!canWrite && <p className="muted">{readOnly}</p>}

        <h3 style={{ marginTop: 16 }}>Review history <span className="badge ok">human decisions</span></h3>
        {reviews.length === 0 ? <p className="muted">No reviews recorded yet.</p> : reviews.map((r) => (
          <div key={r.review_id} className="image-item" style={{ display: "block" }}>
            <div><b>{r.decision}</b> by <code>{r.reviewer_id}</code> • {fmtDate(r.reviewed_at)}</div>
            {r.comments && <div className="muted">Comments: {r.comments}</div>}
            {r.override_severity && <div className="muted">Severity override: {r.override_severity}</div>}
            {r.override_cost_low_inr !== null && r.override_cost_low_inr !== undefined && (
              <div className="muted">Override cost: ₹{r.override_cost_low_inr} – ₹{r.override_cost_high_inr ?? "—"}</div>
            )}
            {r.override_reason && <div className="muted">Override reason: {r.override_reason}</div>}
          </div>
        ))}
      </section>
    </>
  );
}