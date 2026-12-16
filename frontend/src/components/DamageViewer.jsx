import { useSecureImage } from "./SecureImage";

const COLORS = {
  dent: "#e11d48", scratch: "#2563eb", crack: "#16a34a",
  "glass shatter": "#f59e0b", "lamp broken": "#9333ea", "tire flat": "#0891b2",
};

// Draws only the boxes returned by the API. bbox = [x, y, w, h] as fractions of the image.
export default function DamageViewer({ imagePath, detections }) {
  const { src, error } = useSecureImage(imagePath);

  if (error) return <p className="muted">Original image unavailable: {error}</p>;
  if (!src) return <p className="muted">Loading image…</p>;

  const valid = (detections || []).filter(
    (d) => Array.isArray(d.bbox) && d.bbox.length === 4 && d.bbox.every(Number.isFinite)
  );

  return (
    <div>
      <div className="viewer">
        <img src={src} alt="Uploaded vehicle" />
        {valid.map((d, i) => {
          const [x, y, w, h] = d.bbox;
          const color = COLORS[d.class] || "#111827";
          const conf = Number(d.confidence);
          return (
            <div
              key={i}
              className="det-box"
              style={{ left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${h * 100}%`, borderColor: color }}
            >
              <span className="det-label" style={{ background: color }}>
                {d.class} {Number.isFinite(conf) ? Math.round(conf * 100) : 0}%
              </span>
            </div>
          );
        })}
      </div>
      {valid.length === 0 && <p className="muted">No damage detections were returned for this image.</p>}
      <p className="muted">
        Detection boxes are model outputs to assist the adjuster. They are not verified findings or proof of damage.
      </p>
    </div>
  );
}