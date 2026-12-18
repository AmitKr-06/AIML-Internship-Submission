// frontend/app.js
"use strict";

// -----------------------------------------------------------------------------
// API configuration
// -----------------------------------------------------------------------------

if (
  !window.ICV ||
  typeof window.ICV.API_BASE !== "string" ||
  !window.ICV.API_BASE.trim()
) {
  throw new Error(
    "InsureClaim configuration is missing. Check that config.js loads before app.js."
  );
}

const API = window.ICV.API_BASE.replace(/\/+$/, "");

if (!/^https?:\/\//i.test(API)) {
  throw new Error("Invalid InsureClaim API_BASE configuration.");
}

// -----------------------------------------------------------------------------
// Authentication state
//
// The JWT lives in sessionStorage, so it is dropped when the tab closes.
// The role is read from the token only to show or hide controls. The server
// always enforces permissions from the database role.
// -----------------------------------------------------------------------------

const TOKEN_KEY = "icv_token";
const USERNAME_KEY = "icv_username";

function decodeJwtPayload(token) {
  try {
    const part = String(token || "").split(".")[1];
    const base64 = part.replace(/-/g, "+").replace(/_/g, "/");
    const padded = base64 + "=".repeat((4 - (base64.length % 4)) % 4);
    return JSON.parse(atob(padded));
  } catch {
    return null;
  }
}

const auth = {
  get token() {
    try {
      return sessionStorage.getItem(TOKEN_KEY);
    } catch {
      return null;
    }
  },

  get username() {
    try {
      return sessionStorage.getItem(USERNAME_KEY) || "";
    } catch {
      return "";
    }
  },

  get role() {
    const payload = decodeJwtPayload(this.token);
    return payload && typeof payload.role === "string" ? payload.role : "";
  },

  isLoggedIn() {
    const payload = decodeJwtPayload(this.token);
    return Boolean(
      payload &&
      typeof payload.exp === "number" &&
      payload.exp * 1000 > Date.now()
    );
  },

  // Admins and adjusters may write; viewers are read-only (cosmetic check only).
  canWrite() {
    return this.role === "admin" || this.role === "adjuster";
  },

  save(token, username) {
    try {
      sessionStorage.setItem(TOKEN_KEY, token);
      sessionStorage.setItem(USERNAME_KEY, username);
    } catch {
      throw new Error("Browser storage is unavailable, so you cannot stay signed in.");
    }
  },

  clear() {
    try {
      sessionStorage.removeItem(TOKEN_KEY);
      sessionStorage.removeItem(USERNAME_KEY);
    } catch {
      // Nothing to clear when storage is unavailable.
    }
  },
};

function redirectToLogin() {
  const here = location.pathname + location.search;

  const target =
    here.startsWith("/ui/") && !here.startsWith("/ui/login.html")
      ? `/ui/login.html?next=${encodeURIComponent(here)}`
      : "/ui/login.html";

  location.replace(target);
}

// Call first on every protected page. When the user is not signed in it
// redirects and throws, which stops the rest of the page script.
function requireLogin() {
  if (auth.isLoggedIn()) return;

  auth.clear();
  redirectToLogin();
  throw new Error("Redirecting to the login page.");
}

function logout() {
  auth.clear();
  location.replace("/ui/login.html");
}

// -----------------------------------------------------------------------------
// API request helper
// -----------------------------------------------------------------------------

function networkFailure(error) {
  const networkError = new Error(
    "Unable to connect to InsureClaim API. Check that the FastAPI server is running."
  );

  networkError.cause = error;
  return networkError;
}

function sessionExpired() {
  auth.clear();
  redirectToLogin();

  const error = new Error("Your session has expired. Please sign in again.");
  error.status = 401;
  return error;
}

async function api(
  path,
  {
    method = "GET",
    body,
    headers = {},
    isForm = false,
    signal,
    useAuth = true,
  } = {}
) {
  if (typeof path !== "string" || !path.startsWith("/")) {
    throw new Error("API path must be a valid absolute path.");
  }

  const requestHeaders = { ...headers };

  if (useAuth) {
    const token = auth.token;

    if (!token) throw sessionExpired();

    requestHeaders["Authorization"] = `Bearer ${token}`;
  }

  let requestBody = body;

  const isMultipart = body instanceof FormData;

  // JSON requests.
  if (
    !isForm &&
    body !== undefined &&
    body !== null &&
    !isMultipart
  ) {
    requestHeaders["Content-Type"] = "application/json";
    requestBody = JSON.stringify(body);
  }

  // FormData must set its own multipart Content-Type and boundary.
  if (isMultipart) {
    delete requestHeaders["Content-Type"];
  }

  let response;

  try {
    response = await fetch(`${API}${path}`, {
      method,
      headers: requestHeaders,
      body: requestBody,
      signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") {
      throw error;
    }

    throw networkFailure(error);
  }

  // A rejected token ends the session (not for the login call itself).
  if (response.status === 401 && useAuth) {
    throw sessionExpired();
  }

  // Parse JSON responses safely while supporting empty and text responses.
  const responseText = await response.text();

  let data = null;

  if (responseText) {
    try {
      data = JSON.parse(responseText);
    } catch {
      data = responseText;
    }
  }

  if (!response.ok) {
    let message = `HTTP ${response.status}`;

    if (typeof data === "string" && data.trim()) {
      message = data;
    } else if (data && typeof data === "object") {
      const detail = data.detail;

      if (typeof detail === "string") {
        message = detail;
      } else if (Array.isArray(detail)) {
        message = detail
          .map((item) => {
            if (typeof item === "string") return item;

            const location = Array.isArray(item.loc)
              ? item.loc.join(".")
              : "";

            const description =
              item.msg ||
              item.message ||
              JSON.stringify(item);

            return location
              ? `${location}: ${description}`
              : description;
          })
          .join("; ");
      } else if (detail && typeof detail === "object") {
        message =
          detail.message ||
          detail.msg ||
          JSON.stringify(detail);
      } else if (typeof data.message === "string") {
        message = data.message;
      }
    }

    const error = new Error(message);
    error.status = response.status;
    error.data = data;

    throw error;
  }

  return data;
}

// Fetches a protected binary file (for example a stored claim image) with the
// bearer token and returns a blob: URL. The caller revokes it when finished.
async function apiBlobUrl(path, { signal } = {}) {
  if (typeof path !== "string" || !path.startsWith("/")) {
    throw new Error("API path must be a valid absolute path.");
  }

  const token = auth.token;

  if (!token) throw sessionExpired();

  let response;

  try {
    response = await fetch(`${API}${path}`, {
      headers: { Authorization: `Bearer ${token}` },
      signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") {
      throw error;
    }

    throw networkFailure(error);
  }

  if (response.status === 401) {
    throw sessionExpired();
  }

  if (!response.ok) {
    const error = new Error(`HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }

  return URL.createObjectURL(await response.blob());
}

// -----------------------------------------------------------------------------
// DOM helpers
// -----------------------------------------------------------------------------

const $ = (selector) => document.querySelector(selector);

// Disables every control of a form (used for read-only roles).
function disableForm(form) {
  if (!form) return;

  form
    .querySelectorAll("input, select, textarea, button")
    .forEach((element) => {
      element.disabled = true;
    });
}

// -----------------------------------------------------------------------------
// Badge rendering
// -----------------------------------------------------------------------------

function setBadge(element, text, cls = "") {
  if (!element) return;

  element.className = `badge ${cls}`.trim();
  element.textContent = text ?? "";
}

// -----------------------------------------------------------------------------
// Date formatting
// -----------------------------------------------------------------------------

function fmtDate(iso) {
  if (!iso) return "\u2014";

  const date = new Date(iso);

  if (Number.isNaN(date.getTime())) {
    return String(iso);
  }

  return date.toLocaleString();
}

// -----------------------------------------------------------------------------
// HTML escaping
// -----------------------------------------------------------------------------

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => {
    const entities = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    };

    return entities[character];
  });
}

// -----------------------------------------------------------------------------
// Navigation and signed-in user
// -----------------------------------------------------------------------------

function renderHeader(active) {
  const nav = document.getElementById("nav");

  if (!nav) return;

  const role = auth.role;
  const roleLabel = role ? ` (${role})` : "";

  nav.innerHTML = `
    <a
      href="/ui/"
      ${active === "home" ? 'aria-current="page"' : ""}
      style="${active === "home" ? "text-decoration:underline" : ""}"
    >
      Dashboard
    </a>

    <a href="/docs" target="_blank" rel="noopener noreferrer">
      API Docs
    </a>

    <span style="margin-left:16px">
      Signed in: ${esc(auth.username)}${esc(roleLabel)}
    </span>

    <a href="#" id="logoutBtn">Sign out</a>
  `;

  const logoutButton = document.getElementById("logoutBtn");

  if (!logoutButton) return;

  logoutButton.addEventListener("click", (event) => {
    event.preventDefault();
    logout();
  });
}