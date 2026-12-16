import { api } from "./api";

const enc = encodeURIComponent;

export const listClaims = (limit = 200) => api(`/api/v1/claims?limit=${limit}`);
export const getClaim = (id) => api(`/api/v1/claims/${enc(id)}`);
export const createClaim = (claim_number, customer_reference) =>
  api("/api/v1/claims", { method: "POST", body: { claim_number, customer_reference } });

export function uploadImage(claimId, file) {
  const fd = new FormData();
  fd.append("file", file);
  return api(`/api/v1/claims/${enc(claimId)}/images`, { method: "POST", body: fd });
}

export const imageFilePath = (claimId, imageId) =>
  `/api/v1/claims/${enc(claimId)}/images/${enc(imageId)}/file`;