import { api, session } from "./api";

export async function login(username, password) {
  const data = await api("/api/v1/auth/login", {
    method: "POST",
    body: { username, password },
    useAuth: false,
  });
  if (!data?.access_token) throw new Error("The API returned an invalid login response.");
  session.save(data.access_token, username);
  return data;
}

export const logout = () => session.clear();