import { api } from "./api";

export const listUsers = () => api("/api/v1/users?limit=500");
export const createUser = (username, password, role) =>
  api("/api/v1/users", { method: "POST", body: { username, password, role } });
export const setUserActive = (userId, active) =>
  api(`/api/v1/users/${encodeURIComponent(userId)}/${active ? "activate" : "deactivate"}`, { method: "POST" });