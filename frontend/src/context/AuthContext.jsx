import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { decodeJwt, session, setUnauthorizedHandler } from "../services/api";
import * as authApi from "../services/auth";

const AuthContext = createContext(null);
export const useAuth = () => useContext(AuthContext);

// The role is read from the token only to show or hide controls.
// The server enforces every permission from the database role.
function readSession() {
  const payload = decodeJwt(session.token);
  if (!payload || typeof payload.exp !== "number" || payload.exp * 1000 <= Date.now()) {
    session.clear();
    return null;
  }
  return { username: session.username, role: payload.role || "", userId: payload.sub || "", exp: payload.exp };
}

export function AuthProvider({ children }) {
  const [user, setUser] = useState(readSession); // survives browser refresh

  const signOut = useCallback(() => {
    authApi.logout();
    setUser(null);
  }, []);

  useEffect(() => { setUnauthorizedHandler(signOut); }, [signOut]);

  // Log out automatically when the token expires.
  useEffect(() => {
    if (!user) return undefined;
    const ms = Math.max(user.exp * 1000 - Date.now(), 0);
    const timer = setTimeout(signOut, Math.min(ms, 2 ** 31 - 1));
    return () => clearTimeout(timer);
  }, [user, signOut]);

  const signIn = useCallback(async (username, password) => {
    await authApi.login(username, password);
    setUser(readSession());
  }, []);

  const value = useMemo(
    () => ({
      user,
      signIn,
      signOut,
      isAdmin: user?.role === "admin",
      canWrite: user?.role === "admin" || user?.role === "adjuster", // cosmetic only
    }),
    [user, signIn, signOut]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}