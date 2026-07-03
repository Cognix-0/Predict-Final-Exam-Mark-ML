import React, { useState, useEffect } from "react";
import { CheckCircle2, TrendingUp, BarChart2, ShieldAlert, AlertCircle, RefreshCw, Sparkles } from "lucide-react";

interface DashboardProps {
  apiUrl: string;
}

interface PredictionPoint {
  index: number;
  actual: number;
  predicted: number;
  residual: number;
}

interface FeatureImportance {
  name: string;
  weight: number;
}

interface DatasetStats {
  train_samples: number;
  test_samples: number;
  num_features: number;
  features: string[];
}

interface ModelInfo {
  r2_score: number;
  rmse: number;
  mse: number;
  mae: number;
  learning_rate: number;
  iterations: number;
}

interface AnalyticsData {
  cost_history: number[];
  predictions: PredictionPoint[];
  feature_importance: FeatureImportance[];
  dataset_stats: DatasetStats;
  model_info: ModelInfo;
}

export const Dashboard: React.FC<DashboardProps> = ({ apiUrl }) => {
  const [data, setData] = useState<AnalyticsData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [hoveredPoint, setHoveredPoint] = useState<{ x: number; y: number; val: string } | null>(null);

  useEffect(() => {
    const fetchAnalytics = async () => {
      setLoading(true);
      setError(null);
      try {
        const response = await fetch(`${apiUrl}/analytics`);
        if (!response.ok) {
          throw new Error(`Server returned error status code: ${response.status}`);
        }
        const json: AnalyticsData = await response.json();
        setData(json);
      } catch (err: any) {
        console.error(err);
        setError(
          err.message || 
          "Failed to fetch telemetry metrics from the backend. Make sure your FastAPI server is running on the configured port."
        );
      } finally {
        setLoading(false);
      }
    };

    fetchAnalytics();
  }, [apiUrl]);

  if (loading) {
    return (
      <div className="flex h-[450px] flex-col items-center justify-center space-y-4">
        <RefreshCw className="h-10 w-10 animate-spin text-indigo-500" />
        <p className="text-slate-400 text-sm">Loading backend telemetry metrics...</p>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="mx-auto max-w-4xl px-4 py-12 text-center">
        <div className="rounded-2xl border border-red-500/30 bg-red-500/10 p-8 flex flex-col items-center justify-center text-center">
          <AlertCircle className="h-12 w-12 text-red-400 mb-4 animate-bounce" />
          <h3 className="text-lg font-bold text-white mb-2">Backend Connection Required</h3>
          <p className="text-sm text-slate-400 max-w-md mx-auto mb-6">
            The analytics dashboard requires connection to a running FastAPI backend service to query parameter weights, predictions scatter coordinates, and cost histories.
          </p>
          <div className="text-xs text-slate-500 bg-slate-950 p-4 rounded-xl font-mono text-left max-w-lg mb-6 border border-slate-900">
            # Start your backend in terminal:<br />
            python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
          </div>
          <button
            onClick={() => window.location.reload()}
            className="rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow hover:bg-indigo-500 transition duration-250"
          >
            Retry Connection
          </button>
        </div>
      </div>
    );
  }

  const { cost_history, predictions, feature_importance, dataset_stats, model_info } = data;

  // Helper: Sample cost history to avoid rendering 1000 individual elements
  const sampledCosts = cost_history.filter((_, idx) => idx % 20 === 0 || idx === cost_history.length - 1);
  const maxCost = Math.max(...sampledCosts, 10);
  const minCost = Math.min(...sampledCosts, 0);

  // SVG dimensions configs
  const width = 500;
  const height = 280;
  const padding = 45;

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
      {/* Title */}
      <div className="mb-10 text-center md:text-left flex flex-col md:flex-row md:items-center md:justify-between">
        <div>
          <h2 className="text-3xl font-extrabold tracking-tight text-white flex items-center space-x-2">
            <span>Model Analytics Dashboard</span>
            <Sparkles className="h-5 w-5 text-indigo-400 animate-pulse" />
          </h2>
          <p className="mt-2 text-slate-400 text-sm">
            Interactive analytical charts mapping cost optimization, predictions validation, and error properties.
          </p>
        </div>
        <div className="mt-4 md:mt-0 text-xs font-semibold text-slate-500 border border-slate-800 bg-slate-900/40 rounded-full px-4 py-1.5 self-center">
          Connected API: <span className="text-indigo-400">{apiUrl}</span>
        </div>
      </div>

      {/* Model Stats Cards */}
      <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-4 mb-12">
        {/* Card 1 */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/40 p-6 backdrop-blur-sm shadow-lg shadow-black/20">
          <div className="flex items-center space-x-3 text-indigo-400 mb-3">
            <CheckCircle2 className="h-5 w-5" />
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Coefficient of Determination</span>
          </div>
          <p className="text-3xl font-extrabold text-white">{(model_info.r2_score * 100).toFixed(1)}%</p>
          <p className="text-xs text-slate-500 mt-1">Variance explained ($R^2$ Score)</p>
        </div>
        {/* Card 2 */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/40 p-6 backdrop-blur-sm shadow-lg shadow-black/20">
          <div className="flex items-center space-x-3 text-emerald-400 mb-3">
            <TrendingUp className="h-5 w-5" />
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Root Mean Squared Error</span>
          </div>
          <p className="text-3xl font-extrabold text-white">{model_info.rmse.toFixed(3)}</p>
          <p className="text-xs text-slate-500 mt-1">RMSE residuals standard deviation</p>
        </div>
        {/* Card 3 */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/40 p-6 backdrop-blur-sm shadow-lg shadow-black/20">
          <div className="flex items-center space-x-3 text-violet-400 mb-3">
            <BarChart2 className="h-5 w-5" />
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Mean Absolute Error</span>
          </div>
          <p className="text-3xl font-extrabold text-white">{model_info.mae.toFixed(3)}</p>
          <p className="text-xs text-slate-500 mt-1">Average absolute score error (MAE)</p>
        </div>
        {/* Card 4 */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/40 p-6 backdrop-blur-sm shadow-lg shadow-black/20">
          <div className="flex items-center space-x-3 text-amber-400 mb-3">
            <ShieldAlert className="h-5 w-5" />
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Total Observations</span>
          </div>
          <p className="text-3xl font-extrabold text-white">{dataset_stats.train_samples + dataset_stats.test_samples}</p>
          <p className="text-xs text-slate-500 mt-1">{dataset_stats.train_samples} Train / {dataset_stats.test_samples} Test split</p>
        </div>
      </div>

      {/* Grid of Interactive SVG Charts */}
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-2 mb-12">

        {/* 1. Training Cost Optimization Curve */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/30 p-6 backdrop-blur-sm shadow-lg">
          <h3 className="text-base font-bold text-white mb-4">Training Cost Convergence</h3>
          <p className="text-slate-400 text-xs mb-4">
            Interactive cost history mapping mean squared error reductions across gradient descent steps.
          </p>
          <div className="relative w-full overflow-hidden flex justify-center bg-slate-950/60 p-4 rounded-xl border border-slate-900">
            <svg viewBox={`0 0 ${width} ${height}`} className="w-full max-w-[480px] overflow-visible">
              {/* Grid lines */}
              {[0, 0.25, 0.5, 0.75, 1].map((ratio, i) => {
                const yVal = height - padding - ratio * (height - 2 * padding);
                const val = (minCost + ratio * (maxCost - minCost)).toFixed(1);
                return (
                  <g key={i}>
                    <line x1={padding} y1={yVal} x2={width - padding} y2={yVal} stroke="#1e293b" strokeDasharray="3" />
                    <text x={padding - 8} y={yVal + 4} fill="#64748b" fontSize="9" textAnchor="end">{val}</text>
                  </g>
                );
              })}
              {/* X Axis Iteration Ticks */}
              {sampledCosts.map((_, i) => {
                if (i % 10 !== 0 && i !== sampledCosts.length - 1) return null;
                const ratio = i / (sampledCosts.length - 1);
                const xVal = padding + ratio * (width - 2 * padding);
                const label = Math.round(ratio * 1000);
                return (
                  <g key={i}>
                    <line x1={xVal} y1={height - padding} x2={xVal} y2={height - padding + 5} stroke="#334155" />
                    <text x={xVal} y={height - padding + 16} fill="#64748b" fontSize="9" textAnchor="middle">{label}</text>
                  </g>
                );
              })}

              {/* Line path */}
              <path
                d={sampledCosts.map((val, i) => {
                  const x = padding + (i / (sampledCosts.length - 1)) * (width - 2 * padding);
                  const y = height - padding - ((val - minCost) / (maxCost - minCost)) * (height - 2 * padding);
                  return `${i === 0 ? "M" : "L"} ${x} ${y}`;
                }).join(" ")}
                fill="none"
                stroke="#4f46e5"
                strokeWidth="2.5"
                className="drop-shadow-[0_2px_8px_rgba(79,70,229,0.3)]"
              />

              {/* Interaction points */}
              {sampledCosts.map((val, i) => {
                const x = padding + (i / (sampledCosts.length - 1)) * (width - 2 * padding);
                const y = height - padding - ((val - minCost) / (maxCost - minCost)) * (height - 2 * padding);
                return (
                  <circle
                    key={i}
                    cx={x}
                    cy={y}
                    r="4"
                    fill="#818cf8"
                    className="opacity-0 hover:opacity-100 cursor-pointer transition"
                    onMouseEnter={() => {
                      const idx = Math.round((i / (sampledCosts.length - 1)) * 1000);
                      setHoveredPoint({ x, y, val: `Iteration ${idx}: Cost ${val.toFixed(2)}` });
                    }}
                    onMouseLeave={() => setHoveredPoint(null)}
                  />
                );
              })}
            </svg>
            {/* Tooltip Overlay */}
            {hoveredPoint && (
              <div
                className="absolute bg-slate-950/95 border border-indigo-500/40 text-indigo-300 font-mono text-[10px] px-2.5 py-1 rounded shadow-lg pointer-events-none"
                style={{ left: `${(hoveredPoint.x / width) * 100}%`, top: `${(hoveredPoint.y / height) * 100 - 15}%`, transform: 'translateX(-50%)' }}
              >
                {hoveredPoint.val}
              </div>
            )}
          </div>
        </div>

        {/* 2. Actual vs Predicted Scatter */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/30 p-6 backdrop-blur-sm shadow-lg">
          <h3 className="text-base font-bold text-white mb-4">Actual vs. Predicted Scores</h3>
          <p className="text-slate-400 text-xs mb-4">
            Validation targets mapped against linear coefficients predictions. High accuracy centers around the diagonal.
          </p>
          <div className="relative w-full overflow-hidden flex justify-center bg-slate-950/60 p-4 rounded-xl border border-slate-900">
            <svg viewBox={`0 0 ${width} ${height}`} className="w-full max-w-[480px] overflow-visible">
              {/* Reference Grid lines */}
              {[40, 60, 80, 100].map((val, i) => {
                const ratio = (val - 40) / 60;
                const pos = padding + ratio * (width - 2 * padding);
                const posHeight = height - padding - ratio * (height - 2 * padding);
                return (
                  <g key={i}>
                    {/* Horizontal grid line */}
                    <line x1={padding} y1={posHeight} x2={width - padding} y2={posHeight} stroke="#1e293b" strokeDasharray="3" />
                    <text x={padding - 8} y={posHeight + 4} fill="#64748b" fontSize="9" textAnchor="end">{val}</text>
                    {/* Vertical grid line */}
                    <line x1={pos} y1={padding} x2={pos} y2={height - padding} stroke="#1e293b" strokeDasharray="3" />
                    <text x={pos} y={height - padding + 16} fill="#64748b" fontSize="9" textAnchor="middle">{val}</text>
                  </g>
                );
              })}

              {/* Diagonal perfect reference line y = x */}
              <line
                x1={padding}
                y1={height - padding}
                x2={width - padding}
                y2={padding}
                stroke="#ef4444"
                strokeWidth="1.5"
                strokeDasharray="4"
              />

              {/* Scatter points */}
              {predictions.map((p, i) => {
                const ratioX = (p.actual - 40) / 60;
                const ratioY = (p.predicted - 40) / 60;
                const cx = padding + ratioX * (width - 2 * padding);
                const cy = height - padding - ratioY * (height - 2 * padding);
                
                // Keep inside grid view
                if (ratioX < 0 || ratioX > 1 || ratioY < 0 || ratioY > 1) return null;

                return (
                  <circle
                    key={i}
                    cx={cx}
                    cy={cy}
                    r="3"
                    fill="#3b82f6"
                    opacity="0.65"
                    className="hover:scale-150 cursor-pointer transition hover:fill-amber-400"
                    onMouseEnter={() => {
                      setHoveredPoint({ x: cx, y: cy, val: `Act: ${p.actual.toFixed(1)}% | Pred: ${p.predicted.toFixed(1)}%` });
                    }}
                    onMouseLeave={() => setHoveredPoint(null)}
                  />
                );
              })}
            </svg>
            {/* Tooltip Overlay */}
            {hoveredPoint && (
              <div
                className="absolute bg-slate-950/95 border border-blue-500/40 text-blue-300 font-mono text-[10px] px-2.5 py-1 rounded shadow-lg pointer-events-none"
                style={{ left: `${(hoveredPoint.x / width) * 100}%`, top: `${(hoveredPoint.y / height) * 100 - 15}%`, transform: 'translateX(-50%)' }}
              >
                {hoveredPoint.val}
              </div>
            )}
          </div>
        </div>

        {/* 3. Residual Error Plot */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/30 p-6 backdrop-blur-sm shadow-lg">
          <h3 className="text-base font-bold text-white mb-4">Residual Errors Scatter</h3>
          <p className="text-slate-400 text-xs mb-4">
            Residuals (actual - prediction) plotted against predictions. Random zero-centered scatter highlights homoscedasticity.
          </p>
          <div className="relative w-full overflow-hidden flex justify-center bg-slate-950/60 p-4 rounded-xl border border-slate-900">
            <svg viewBox={`0 0 ${width} ${height}`} className="w-full max-w-[480px] overflow-visible">
              {/* Reference Grid lines */}
              {[-10, -5, 0, 5, 10].map((val, i) => {
                const ratio = (val + 10) / 20;
                const posHeight = height - padding - ratio * (height - 2 * padding);
                return (
                  <g key={i}>
                    {/* Horizontal grid line */}
                    <line x1={padding} y1={posHeight} x2={width - padding} y2={posHeight} stroke={val === 0 ? "#ef4444" : "#1e293b"} strokeWidth={val === 0 ? "1.5" : "1"} strokeDasharray={val === 0 ? "0" : "3"} />
                    <text x={padding - 8} y={posHeight + 4} fill="#64748b" fontSize="9" textAnchor="end">{val}</text>
                  </g>
                );
              })}
              {/* X Axis Predictions Ticks */}
              {[40, 60, 80, 100].map((val, i) => {
                const ratio = (val - 40) / 60;
                const pos = padding + ratio * (width - 2 * padding);
                return (
                  <g key={i}>
                    <line x1={pos} y1={height - padding} x2={pos} y2={height - padding + 5} stroke="#334155" />
                    <text x={pos} y={height - padding + 16} fill="#64748b" fontSize="9" textAnchor="middle">{val}</text>
                  </g>
                );
              })}

              {/* Scatter points */}
              {predictions.map((p, i) => {
                const ratioX = (p.predicted - 40) / 60;
                const ratioY = (p.residual + 10) / 20; // range [-10, 10]
                const cx = padding + ratioX * (width - 2 * padding);
                const cy = height - padding - ratioY * (height - 2 * padding);
                
                if (ratioX < 0 || ratioX > 1 || ratioY < 0 || ratioY > 1) return null;

                return (
                  <circle
                    key={i}
                    cx={cx}
                    cy={cy}
                    r="3"
                    fill="#a78bfa"
                    opacity="0.65"
                    className="hover:scale-150 cursor-pointer transition hover:fill-amber-400"
                    onMouseEnter={() => {
                      setHoveredPoint({ x: cx, y: cy, val: `Pred: ${p.predicted.toFixed(1)}% | Error: ${p.residual.toFixed(2)}` });
                    }}
                    onMouseLeave={() => setHoveredPoint(null)}
                  />
                );
              })}
            </svg>
            {/* Tooltip Overlay */}
            {hoveredPoint && (
              <div
                className="absolute bg-slate-950/95 border border-violet-500/40 text-violet-300 font-mono text-[10px] px-2.5 py-1 rounded shadow-lg pointer-events-none"
                style={{ left: `${(hoveredPoint.x / width) * 100}%`, top: `${(hoveredPoint.y / height) * 100 - 15}%`, transform: 'translateX(-50%)' }}
              >
                {hoveredPoint.val}
              </div>
            )}
          </div>
        </div>

        {/* 4. Feature Contributions Weight */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/30 p-6 backdrop-blur-sm shadow-lg flex flex-col justify-between">
          <div>
            <h3 className="text-base font-bold text-white mb-4">Relative Feature Weights</h3>
            <p className="text-slate-400 text-xs mb-6">
              Coefficients learned via Batch Gradient Descent mapping the relative scaling effects on exam scores.
            </p>
            <div className="space-y-4">
              {feature_importance.map((f, idx) => {
                const maxWeight = Math.max(...feature_importance.map(x => Math.abs(x.weight)), 1);
                const percent = (Math.abs(f.weight) / maxWeight) * 100;
                const sign = f.weight >= 0 ? "+" : "-";
                
                return (
                  <div key={idx} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-300 font-semibold">{f.name.replace(/_/g, " ")}</span>
                      <span className={`${f.weight >= 0 ? "text-emerald-400" : "text-rose-400"} font-mono`}>
                        {sign}{Math.abs(f.weight).toFixed(2)}
                      </span>
                    </div>
                    <div className="h-1.5 w-full bg-slate-950 rounded-full overflow-hidden border border-slate-900">
                      <div 
                        className={`h-full rounded-full ${f.weight >= 0 ? "bg-indigo-500" : "bg-rose-500"}`} 
                        style={{ width: `${percent}%` }}
                      ></div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

      </div>
    </div>
  );
};
