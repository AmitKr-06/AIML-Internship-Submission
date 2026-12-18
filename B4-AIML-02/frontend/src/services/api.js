import axios from "axios";

const api = axios.create({
  baseURL: "/api",
  timeout: 15000,
});


// DASHBOARD

export const getDashboardData = async () => {
  const [healthResponse, campaignResponse, experimentResponse] =
    await Promise.all([
      api.get("/health"),
      api.get("/campaign/results"),
      api.get("/experiments?limit=100&offset=0"),
    ]);

  return {
    health: healthResponse.data,
    campaigns: campaignResponse.data.data || [],
    experiments: experimentResponse.data.data || [],
    experimentCount: experimentResponse.data.total_returned || 0,
  };
};

// CHURN PREDICTION

export const predictChurn = async (customerData) => {
  const response = await api.post("/churn/predict", customerData);
  return response.data;
};

// UPLIFT PREDICTION

export const predictUplift = async (customerData, estimator) => {
  const response = await api.post("/uplift/predict", {
    ...customerData,
    estimator,
  });

  return response.data;
};

// CAMPAIGN OPTIMIZATION

export const optimizeCampaign = async (budget) => {
  const response = await api.post(
    "/campaign/optimize",
    { budget },
    { timeout: 120000 }
  );

  return response.data;
};

// CAMPAIGN RESULTS

export const getCampaignResults = async (campaignId = null) => {
  const response = await api.get("/campaign/results", {
    params: campaignId ? { campaign_id: campaignId } : {},
  });

  return response.data;
};

// EXPERIMENT MANAGEMENT

// Get experiment list
export const getExperiments = async (limit = 50, offset = 0) => {
  const response = await api.get("/experiments", {
    params: { limit, offset },
  });

  return response.data;
};

// Create a new experiment
export const createExperiment = async (experimentData) => {
  const response = await api.post(
    "/experiments/create",
    experimentData
  );

  return response.data;
};

// Get one experiment by ID
export const getExperimentById = async (experimentId) => {
  const response = await api.get(`/experiments/${experimentId}`);
  return response.data;
};

// Get experiment participants
export const getExperimentParticipants = async (
  experimentId,
  limit = 100,
  offset = 0
) => {
  const response = await api.get(
    `/experiments/${experimentId}/participants`,
    {
      params: { limit, offset },
    }
  );

  return response.data;
};

// Get experiment statistical results
export const getExperimentResults = async (experimentId) => {
  const response = await api.get(
    `/experiments/${experimentId}/results`
  );

  return response.data;
};


// CUSTOMER MANAGEMENT

// Get customers with search, filters and pagination
export const getCustomers = async ({
  limit = 20,
  offset = 0,
  search = "",
  churned = "",
  contract = "",
  internet_service = "",
} = {}) => {
  const response = await api.get("/customers", {
    params: {
      limit,
      offset,
      ...(search ? { search } : {}),
      ...(churned !== "" ? { churned } : {}),
      ...(contract ? { contract } : {}),
      ...(internet_service ? { internet_service } : {}),
    },
  });

  return response.data;
};

// Get complete customer profile
export const getCustomerById = async (customerId) => {
  const response = await api.get(`/customers/${encodeURIComponent(customerId)}`);
  return response.data;
};


export default api;
