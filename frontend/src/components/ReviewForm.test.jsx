import { fireEvent, render, screen } from "@testing-library/react";
import { expect, test, vi } from "vitest";
import ReviewForm from "./ReviewForm";
import * as svc from "../services/assessments";

vi.mock("../services/assessments", () => ({ submitReview: vi.fn() }));

test("rejects low cost above high cost without calling the API", () => {
  render(<ReviewForm assessmentId="a1" />);
  fireEvent.change(screen.getByLabelText(/override cost low/i), { target: { value: "20000" } });
  fireEvent.change(screen.getByLabelText(/override cost high/i), { target: { value: "10000" } });
  fireEvent.click(screen.getByRole("button", { name: /submit review/i }));
  expect(screen.getByText(/cannot exceed/i)).toBeInTheDocument();
  expect(svc.submitReview).not.toHaveBeenCalled();
});

test("requires a reason when an override is supplied", () => {
  render(<ReviewForm assessmentId="a1" />);
  fireEvent.change(screen.getByLabelText(/override severity/i), { target: { value: "severe" } });
  fireEvent.click(screen.getByRole("button", { name: /submit review/i }));
  expect(screen.getByText(/override reason/i, { selector: "span" })).toBeInTheDocument();
  expect(svc.submitReview).not.toHaveBeenCalled();
});