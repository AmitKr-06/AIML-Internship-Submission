import { useEffect, useState } from "react";
import { apiBlobUrl } from "../services/api";

// The image route needs the bearer token, so fetch it and show it from a blob: URL.
export function useSecureImage(path) {
  const [src, setSrc] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!path) return undefined;
    const controller = new AbortController();
    let objectUrl = null;
    setSrc(null);
    setError(null);

    apiBlobUrl(path, { signal: controller.signal })
      .then((url) => {
        if (controller.signal.aborted) URL.revokeObjectURL(url);
        else { objectUrl = url; setSrc(url); }
      })
      .catch((e) => { if (e?.name !== "AbortError") setError(e.message); });

    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [path]);

  return { src, error };
}

export default function SecureImage({ path, alt, className, style }) {
  const { src, error } = useSecureImage(path);
  if (error) return <span className="muted">Image unavailable ({error})</span>;
  if (!src) return <span className="muted">Loading image…</span>;
  return <img src={src} alt={alt} className={className} style={style} />;
}