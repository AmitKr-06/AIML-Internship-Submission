import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, expect, test } from "vitest";
import App from "./App";
import { AuthProvider } from "./context/AuthContext";

beforeEach(() => sessionStorage.clear());

function renderAt(path) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <AuthProvider><App /></AuthProvider>
    </MemoryRouter>
  );
}

test("unauthenticated users are redirected to the login page", () => {
  renderAt("/claims");
  expect(screen.getByRole("heading", { name: /sign in/i })).toBeInTheDocument();
});

test("an expired token is not accepted", () => {
  const payload = btoa(JSON.stringify({ sub: "u1", role: "admin", exp: 1 }));
  sessionStorage.setItem("icv_token", `x.${payload}.y`);
  renderAt("/users");
  expect(screen.getByRole("heading", { name: /sign in/i })).toBeInTheDocument();
});