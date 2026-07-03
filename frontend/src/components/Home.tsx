import React from "react";
import { ArrowRight, BrainCircuit, ShieldAlert, Sparkles, BookOpen } from "lucide-react";

interface HomeProps {
  setCurrentPage: (page: "home" | "prediction" | "about" | "dashboard") => void;
}

export const Home: React.FC<HomeProps> = ({ setCurrentPage }) => {
  return (
    <div className="relative isolate overflow-hidden bg-slate-950 py-12 sm:py-16">
      {/* Glow Effects */}
      <div className="absolute inset-y-0 right-1/2 -z-10 mr-16 w-[200%] origin-bottom-left skew-x-[-30deg] bg-slate-900 shadow-xl ring-1 ring-white/10 [mask-image:radial-gradient(100%_100%_at_top_left,white,transparent)]" />
      
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 text-center">
        {/* Banner */}
        <div className="mx-auto max-w-2xl lg:max-w-4xl">
          <div className="inline-flex items-center space-x-2 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-4 py-1.5 text-sm font-semibold text-indigo-400 mb-6">
            <Sparkles className="h-4 w-4" />
            <span>Built Completely From Scratch (No scikit-learn)</span>
          </div>
          
          <h1 className="text-4xl font-extrabold tracking-tight text-white sm:text-6xl bg-gradient-to-b from-white via-slate-100 to-slate-400 bg-clip-text text-transparent">
            Predict Final Exam Scores <br />
            <span className="bg-gradient-to-r from-indigo-400 to-violet-400 bg-clip-text text-transparent">
              With Pure Mathematics
            </span>
          </h1>
          
          <p className="mt-6 text-lg leading-8 text-slate-400 max-w-2xl mx-auto">
            EduPredict AI is an educational data science application that predicts student exam performance 
            using multiple linear regression. No machine learning libraries, no black-box APIs—just matrix equations 
            and gradient descent optimization written from first principles.
          </p>
          
          {/* CTA Buttons */}
          <div className="mt-10 flex items-center justify-center gap-x-6">
            <button
              onClick={() => setCurrentPage("prediction")}
              className="flex items-center space-x-2 rounded-xl bg-indigo-600 px-6 py-3.5 text-base font-semibold text-white shadow-lg shadow-indigo-500/20 hover:bg-indigo-500 hover:shadow-indigo-500/30 transition duration-300"
            >
              <span>Test the Predictor</span>
              <ArrowRight className="h-5 w-5" />
            </button>
            <button
              onClick={() => setCurrentPage("about")}
              className="flex items-center space-x-2 rounded-xl border border-slate-800 bg-slate-900 px-6 py-3.5 text-base font-semibold text-slate-300 hover:bg-slate-800 hover:text-white transition duration-300"
            >
              <BookOpen className="h-5 w-5" />
              <span>Explore the Math</span>
            </button>
          </div>
        </div>

        {/* Feature Grid */}
        <div className="mx-auto mt-20 max-w-2xl lg:max-w-none">
          <dl className="grid max-w-xl grid-cols-1 gap-x-8 gap-y-16 lg:max-w-none lg:grid-cols-3">
            {/* Card 1 */}
            <div className="flex flex-col items-center p-6 rounded-2xl border border-slate-800/60 bg-slate-900/50 backdrop-blur-sm">
              <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-500/10 text-indigo-400 mb-4">
                <BrainCircuit className="h-6 w-6" />
              </div>
              <dt className="text-lg font-bold text-white leading-7">Multiple Linear Regression</dt>
              <dd className="mt-2 text-center text-sm text-slate-400 leading-6">
                Uses a vectorized model hypothesis y_pred = Xw + b computed inside a raw NumPy matrix engine.
              </dd>
            </div>
            {/* Card 2 */}
            <div className="flex flex-col items-center p-6 rounded-2xl border border-slate-800/60 bg-slate-900/50 backdrop-blur-sm">
              <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-emerald-500/10 text-emerald-400 mb-4">
                <Sparkles className="h-6 w-6" />
              </div>
              <dt className="text-lg font-bold text-white leading-7">Manual Standardization</dt>
              <dd className="mt-2 text-center text-sm text-slate-400 leading-6">
                Implements Z-score normalization from scratch using training averages to avoid testing dataset leakage.
              </dd>
            </div>
            {/* Card 3 */}
            <div className="flex flex-col items-center p-6 rounded-2xl border border-slate-800/60 bg-slate-900/50 backdrop-blur-sm">
              <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-violet-500/10 text-violet-400 mb-4">
                <ShieldAlert className="h-6 w-6" />
              </div>
              <dt className="text-lg font-bold text-white leading-7">FastAPI API Backend</dt>
              <dd className="mt-2 text-center text-sm text-slate-400 leading-6">
                Serves pre-fit weights via an API featuring input bounds verification using Pydantic.
              </dd>
            </div>
          </dl>
        </div>
      </div>
    </div>
  );
};
