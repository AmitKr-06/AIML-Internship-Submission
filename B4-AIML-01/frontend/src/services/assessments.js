import { api } from "./api";

const enc = encodeURIComponent;

export const runAssessment = (claimId, imageId) =>
  api(`/api/v1/claims/${enc(claimId)}/assess`, { method: "POST", body: { image_id: imageId || null } });

export const listAssessments = (claimId) => api(`/api/v1/claims/${enc(claimId)}/assessments`);

export const listReviews = (assessmentId) => api(`/api/v1/assessments/${enc(assessmentId)}/reviews`);
export const submitReview = (assessmentId, body) =>
  api(`/api/v1/assessments/${enc(assessmentId)}/review`, { method: "POST", body });

export const createFraudScreening = (claimId, payload) =>
  api(`/api/v1/claims/${enc(claimId)}/fraud-screenings`, { method: "POST", body: payload });

export async function listFraudScreenings(claimId) {
  try {
    const data = await api(`/api/v1/claims/${enc(claimId)}/fraud-screenings`);
    return data.screenings || [];
  } catch (e) {
    if (e.status === 404) return [];
    throw e;
  }
}