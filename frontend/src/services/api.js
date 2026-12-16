// Single place for the API base URL and every HTTP call.
// Empty base = same origin (production and the Vite dev proxy).
const BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

const TOKEN_KEY = "icv_token";
const USERNAME_KEY = "icv_username";

export function decodeJwt(token) {
  try {
    const part = String(token || "").split(".")[1];
    const b64 = part.replace(/-/g, "+").replace(/_/g, "/");
    return JSON.parse(atob(b64 + "=".repeat((4 - (b64.length % 4)) % 4)));
  } catch {
    return null;
  }
}

export const session = {
  get token() {
    try { return sessionStorage.getItem(TOKEN_KEY); } catch { return null; }
  },
  get username() {
    try { return sessionStorage.getItem(USERNAME_KEY) || ""; } catch { return ""; }
  },
  save(token, username) {
    sessionStorage.setItem(TOKEN_KEY, token);
    sessionStorage.setItem(USERNAME_KEY, username);
  },
  clear() {
    try {
      sessionStorage.removeItem(TOKEN_KEY);
      sessionStorage.removeItem(USERNAME_KEY);
    } catch { /* storage unavailable */ }
  },
};

let onUnauthorized = () => {};
export const setUnauthorizedHandler = (fn) => { onUnauthorized = fn; };

export class ApiError extends Error {
  constructor(status, message, data) {
    super(message);
    this.status = status;
    this.data = data;
  }
}

function buildMessage(data, status) {
  if (typeof data === "string" && data.trim()) return data;
  const detail = data?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((i) => {
        if (typeof i === "string") return i;
        const loc = Array.isArray(i.loc) ? i.loc.join(".") : "";
        const msg = i.msg || i.message || JSON.stringify(i);
        return loc ? `${loc}: ${msg}` : msg;
      })
      .join("; ");
  }
  if (detail && typeof detail === "object") return detail.message || detail.msg || JSON.stringify(detail);
  if (typeof data?.message === "string") return data.message;
  return `HTTP ${status}`;
}

function sessionExpired() {
  session.clear();
  onUnauthorized();
  return new ApiError(401, "Your session has expired. Please sign in again.");
}

const networkFailure = () =>
  new ApiError(0, "Unable to connect to InsureClaim API. Check that the FastAPI server is running.");

export async function api(path, { method = "GET", body, useAuth = true, signal } = {}) {
  const headers = {};
  if (useAuth) {
    if (!session.token) throw sessionExpired();
    headers.Authorization = `Bearer ${session.token}`;
  }

  let payload;
  if (body instanceof FormData) {
    payload = body; // browser sets the multipart boundary
  } else if (body !== undefined && body !== null) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }

  let res;
  try {
    res = await fetch(`${BASE}${path}`, { method, headers, body: payload, signal });
  } catch (e) {
    if (e?.name === "AbortError") throw e;
    throw networkFailure();
  }

  if (res.status === 401 && useAuth) throw sessionExpired();

  const text = await res.text();
  let data = null;
  if (text) {
    try { data = JSON.parse(text); } catch { data = text; }
  }
  if (!res.ok) throw new ApiError(res.status, buildMessage(data, res.status), data);
  return data;
}

// Protected binary (stored claim images). Caller must revoke the returned blob URL.
export async function apiBlobUrl(path, { signal } = {}) {
  if (!session.token) throw sessionExpired();
  let res;
  try {
    res = await fetch(`${BASE}${path}`, {
      headers: { Authorization: `Bearer ${session.token}` },
      signal,
    });
  } catch (e) {
    if (e?.name === "AbortError") throw e;
    throw networkFailure();
  }
  if (res.status === 401) throw sessionExpired();
  if (!res.ok) throw new ApiError(res.status, `HTTP ${res.status}`);
  return URL.createObjectURL(await res.blob());
}