
import { Navigate, Route, Routes } from "react-router-dom";

import Sidebar from "./components/Sidebar";
import Navbar from "./components/Navbar";

import Dashboard from "./pages/Dashboard";
import ChurnPrediction from "./pages/ChurnPrediction";
import UpliftPrediction from "./pages/UpliftPrediction";
import CampaignOptimization from "./pages/CampaignOptimization";
import CampaignResults from "./pages/CampaignResults";
import Experiments from "./pages/Experiments";
import Customers from "./pages/Customers";


function Placeholder({ title }) {
  return (
    <div className="page-container">
      <div className="page-heading">
        <h1>{title}</h1>
        <p>This section will be connected to the ChurnShield API.</p>
      </div>
    </div>
  );
}


export default function App() {
  return (
    <div className="app-layout">
      <Sidebar />

      <main className="main-content">
        <Navbar />

        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/churn" element={<ChurnPrediction />} />
          <Route path="/uplift" element={<UpliftPrediction />} />

          <Route
            path="/campaigns/optimize"
            element={<CampaignOptimization />}
          />

          <Route
            path="/campaigns/results"
            element={<CampaignResults />}
          />

          <Route
            path="/experiments"
            element={<Experiments />}
          />

          <Route
            path="/customers"
            element={<Customers />}
          />

          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}
