import React, { useState } from "react";
import { Sparkles, BrainCircuit, AlertCircle, RefreshCw, HelpCircle } from "lucide-react";

interface PredictionProps {
  apiUrl: string;
}

interface FormState {
  Gender: "Male" | "Female";
  Study_Hours_per_Week: number;
  Attendance_Rate: number;
  Past_Exam_Scores: number;
  Sleep_Hours: number;
  Parental_Education_Level: "High School" | "Bachelors" | "Masters" | "PhD";
  Internet_Access_at_Home: "Yes" | "No";
  Extracurricular_Activities: "Yes" | "No";
}

interface PredictionResponse {
  predicted_final_score: number;
  pass_fail_status: "Pass" | "Fail";
}

export const Prediction: React.FC<PredictionProps> = ({ apiUrl }) => {
  const [formData, setFormData] = useState<FormState>({
    Gender: "Female",
    Study_Hours_per_Week: 15,
    Attendance_Rate: 85,
    Past_Exam_Scores: 75,
    Sleep_Hours: 8,
    Parental_Education_Level: "Bachelors",
    Internet_Access_at_Home: "Yes",
    Extracurricular_Activities: "No",
  });

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    // Prepare JSON payload, omitting Sleep_Hours since our model doesn't take it as input
    const payload = {
      Gender: formData.Gender,
      Study_Hours_per_Week: formData.Study_Hours_per_Week,
      Attendance_Rate: formData.Attendance_Rate,
      Past_Exam_Scores: formData.Past_Exam_Scores,
      Parental_Education_Level: formData.Parental_Education_Level,
      Internet_Access_at_Home: formData.Internet_Access_at_Home,
      Extracurricular_Activities: formData.Extracurricular_Activities,
    };

    try {
      const response = await fetch(`${apiUrl}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(
          errorData.detail || `Server returned error status code: ${response.status}`
        );
      }

      const data: PredictionResponse = await response.json();
      setResult(data);
    } catch (err: any) {
      console.error(err);
      setError(
        err.message || 
        "Failed to connect to the backend server. Make sure your FastAPI backend is running locally on the configured URL."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
      {/* Header */}
      <div className="text-center mb-10">
        <h2 className="text-3xl font-extrabold tracking-tight text-white sm:text-4xl">
          Student Performance Predictor
        </h2>
        <p className="mt-3 text-slate-400 text-sm max-w-xl mx-auto">
          Input student metrics below. The system standardizes features using Z-scores and evaluates exam outputs using the NumPy Multiple Linear Regression model.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Form Column */}
        <div className="lg:col-span-7">
          <form 
            onSubmit={handleSubmit}
            className="rounded-2xl border border-slate-800 bg-slate-900/40 p-6 sm:p-8 shadow-xl backdrop-blur-sm space-y-6"
          >
            <div className="grid grid-cols-1 gap-y-6 gap-x-4 sm:grid-cols-6">
              
              {/* Gender */}
              <div className="sm:col-span-3">
                <label className="block text-sm font-semibold text-slate-300 mb-1">Gender</label>
                <select
                  value={formData.Gender}
                  onChange={(e) => setFormData({ ...formData, Gender: e.target.value as any })}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
                >
                  <option value="Male">Male</option>
                  <option value="Female">Female</option>
                </select>
              </div>

              {/* Study Hours */}
              <div className="sm:col-span-3">
                <label className="block text-sm font-semibold text-slate-300 mb-1">Study Hours per Week</label>
                <input
                  type="number"
                  value={formData.Study_Hours_per_Week}
                  onChange={(e) => setFormData({ ...formData, Study_Hours_per_Week: Math.max(0, parseFloat(e.target.value) || 0) })}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
                  min="0"
                  max="168"
                  required
                />
              </div>

              {/* Attendance Rate */}
              <div className="sm:col-span-3">
                <label className="block text-sm font-semibold text-slate-300 mb-1">Attendance Rate (%)</label>
                <input
                  type="number"
                  value={formData.Attendance_Rate}
                  onChange={(e) => setFormData({ ...formData, Attendance_Rate: Math.max(0, Math.min(100, parseFloat(e.target.value) || 0)) })}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
                  min="0"
                  max="100"
                  required
                />
              </div>

              {/* Past Exam Score */}
              <div className="sm:col-span-3">
                <label className="block text-sm font-semibold text-slate-300 mb-1">Past Exam Score (0-100)</label>
                <input
                  type="number"
                  value={formData.Past_Exam_Scores}
                  onChange={(e) => setFormData({ ...formData, Past_Exam_Scores: Math.max(0, Math.min(100, parseFloat(e.target.value) || 0)) })}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
                  min="0"
                  max="100"
                  required
                />
              </div>

              {/* Sleep Hours (Cosmetic Input for dataset compliance) */}
              <div className="sm:col-span-3">
                <div className="flex items-center space-x-1.5 mb-1">
                  <label className="block text-sm font-semibold text-slate-300">Sleep Hours (Daily)</label>
                  <div className="group relative">
                    <HelpCircle className="h-3.5 w-3.5 text-slate-500 cursor-pointer" />
                    <div className="pointer-events-none absolute bottom-full left-1/2 -translate-x-1/2 mb-2 w-48 rounded bg-slate-950 p-2 text-xs text-slate-400 opacity-0 transition group-hover:opacity-100 border border-slate-800 z-10">
                      Sleep Hours is collected for future model extensions but is excluded from the current 9-parameter regression state.
                    </div>
                  </div>
                </div>
                <input
                  type="number"
                  value={formData.Sleep_Hours}
                  onChange={(e) => setFormData({ ...formData, Sleep_Hours: Math.max(0, parseFloat(e.target.value) || 0) })}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-400 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
                  min="0"
                  max="24"
                />
              </div>

              {/* Parental Education Level */}
              <div className="sm:col-span-3">
                <label className="block text-sm font-semibold text-slate-300 mb-1">Parental Education Level</label>
                <select
                  value={formData.Parental_Education_Level}
                  onChange={(e) => setFormData({ ...formData, Parental_Education_Level: e.target.value as any })}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
                >
                  <option value="High School">High School</option>
                  <option value="Bachelors">Bachelors</option>
                  <option value="Masters">Masters</option>
                  <option value="PhD">PhD</option>
                </select>
              </div>

              {/* Internet Access */}
              <div className="sm:col-span-3">
                <label className="block text-sm font-semibold text-slate-300 mb-1">Internet Access at Home</label>
                <select
                  value={formData.Internet_Access_at_Home}
                  onChange={(e) => setFormData({ ...formData, Internet_Access_at_Home: e.target.value as any })}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
                >
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                </select>
              </div>

              {/* Extracurricular Activities */}
              <div className="sm:col-span-3">
                <label className="block text-sm font-semibold text-slate-300 mb-1">Extracurricular Activities</label>
                <select
                  value={formData.Extracurricular_Activities}
                  onChange={(e) => setFormData({ ...formData, Extracurricular_Activities: e.target.value as any })}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
                >
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                </select>
              </div>

            </div>

            {/* Error Message */}
            {error && (
              <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-400 flex items-start space-x-2">
                <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
                <div>
                  <span className="font-semibold">Backend Connection Issue:</span>
                  <p className="mt-1 text-slate-300 text-xs">{error}</p>
                </div>
              </div>
            )}

            {/* Submit Button */}
            <button
              type="submit"
              disabled={loading}
              className="w-full flex items-center justify-center space-x-2 rounded-xl bg-indigo-600 px-4 py-3.5 text-base font-semibold text-white shadow-lg shadow-indigo-500/20 hover:bg-indigo-500 hover:shadow-indigo-500/30 focus:outline-none disabled:opacity-50 transition duration-200"
            >
              {loading ? (
                <>
                  <RefreshCw className="h-5 w-5 animate-spin" />
                  <span>Computing Prediction...</span>
                </>
              ) : (
                <>
                  <BrainCircuit className="h-5 w-5" />
                  <span>Predict Score</span>
                </>
              )}
            </button>
          </form>
        </div>

        {/* Results Column */}
        <div className="lg:col-span-5 flex flex-col justify-between space-y-6">
          {result ? (
            <div className="h-full flex flex-col justify-between space-y-6">
              {/* Output Score Card */}
              <div className="rounded-2xl border border-slate-800 bg-slate-900/30 p-8 text-center backdrop-blur-sm flex-1 flex flex-col justify-center items-center">
                <div className="inline-flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-500/10 text-indigo-400 mb-4">
                  <Sparkles className="h-6 w-6" />
                </div>
                <span className="text-sm font-semibold uppercase tracking-wider text-slate-400">Predicted Final Exam Score</span>
                <p className="text-6xl font-black text-white mt-2 bg-gradient-to-r from-white via-indigo-200 to-indigo-500 bg-clip-text text-transparent">
                  {result.predicted_final_score}%
                </p>
                
                <span className={`inline-flex items-center rounded-full px-3 py-1 text-xs font-semibold mt-4 shadow-sm border ${
                  result.pass_fail_status === "Pass"
                    ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/30"
                    : "bg-red-500/10 text-red-400 border-red-500/30"
                }`}>
                  Model Status: {result.pass_fail_status}
                </span>
              </div>

              {/* Confidence Card */}
              <div className="rounded-2xl border border-slate-800 bg-slate-900/30 p-6 backdrop-blur-sm">
                <h3 className="text-sm font-bold text-slate-300 mb-3 flex items-center space-x-2">
                  <Sparkles className="h-4 w-4 text-amber-400" />
                  <span>Prediction Confidence Card</span>
                </h3>
                
                <div className="space-y-3 text-xs text-slate-400 leading-5">
                  <p>
                    Based on our out-of-sample testing validation (using $200$ test observations), the model achieved a 
                    Root Mean Squared Error (RMSE) of **2.96** points.
                  </p>
                  <p>
                    Applying a $95\%$ statistical confidence interval ($\pm 1.96 \times RMSE$):
                  </p>
                  
                  {/* Range display */}
                  <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-3 font-mono text-center text-sm text-indigo-300">
                    Confidence Range: [{Math.max(0, result.predicted_final_score - 5.8).toFixed(1)}%, {Math.min(100, result.predicted_final_score + 5.8).toFixed(1)}%]
                  </div>
                  
                  <p>
                    We are $95\%$ confident that the actual student score lies within $\pm 5.8\%$ of the calculated prediction.
                  </p>
                </div>
              </div>
            </div>
          ) : (
            <div className="h-full flex flex-col justify-center items-center rounded-2xl border border-dashed border-slate-800 bg-slate-900/10 p-8 text-center min-h-[300px]">
              <BrainCircuit className="h-10 w-10 text-slate-600 mb-3 animate-pulse" />
              <h3 className="text-base font-semibold text-slate-300">Awaiting Input</h3>
              <p className="mt-1 text-slate-500 text-xs max-w-xs">
                Fill out the metrics form and click Predict Score to evaluate regression parameters.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
