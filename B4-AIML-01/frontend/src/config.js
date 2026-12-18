"use strict";

// frontend/config.js
window.ICV = {
  // Use the same origin as FastAPI so the frontend works
  // locally and when deployed behind the same host.
  API_BASE: window.location.origin,
};