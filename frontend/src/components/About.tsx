import React from "react";
import { BookOpen, HelpCircle } from "lucide-react";

export const About: React.FC = () => {
  return (
    <div className="mx-auto max-w-4xl px-4 py-12 sm:px-6 lg:px-8">
      <div className="text-center mb-12">
        <h2 className="text-3xl font-extrabold tracking-tight text-white sm:text-4xl">
          About the Project & Mathematical Formulations
        </h2>
        <p className="mt-4 text-lg text-slate-400">
          Understanding the mathematical operations driving our Multiple Linear Regression model from scratch.
        </p>
      </div>

      <div className="space-y-12">
        {/* Section 1 */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-8 backdrop-blur-sm">
          <h3 className="flex items-center space-x-2 text-xl font-bold text-white mb-4">
            <BookOpen className="h-5 w-5 text-indigo-400" />
            <span>1. Vectorized Prediction Hypothesis</span>
          </h3>
          <p className="text-slate-300 text-sm leading-6 mb-4">
            Given N student samples, each with D features, we represent features in a matrix X (dimension N x D). 
            The regression coefficients (weights) are a vector w (dimension D), and the bias intercept is a scalar b.
            We compute predictions y_pred for all samples simultaneously:
          </p>
          <div className="rounded-lg bg-slate-950 p-4 font-mono text-indigo-300 text-center text-lg border border-slate-800/80 mb-4">
            {"\u0177 = X \u00B7 w + b"}
          </div>
          <p className="text-slate-400 text-xs">
            Using optimized matrix dot product algorithms via NumPy, we avoid explicit slow loops in Python, leveraging parallel CPU vector instructions.
          </p>
        </div>

        {/* Section 2 */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-8 backdrop-blur-sm">
          <h3 className="flex items-center space-x-2 text-xl font-bold text-white mb-4">
            <HelpCircle className="h-5 w-5 text-indigo-400" />
            <span>2. Mean Squared Error (MSE) Cost Function</span>
          </h3>
          <p className="text-slate-300 text-sm leading-6 mb-4">
            The Mean Squared Error cost J(w, b) measures model loss. The factor of 2 in the denominator is a standard mathematical convenience that cancels out during differentiation:
          </p>
          <div className="rounded-lg bg-slate-950 p-4 font-mono text-indigo-300 text-center text-lg border border-slate-800/80 mb-4">
            {"J(w, b) = \u200B1\u200B / (2m) * \u2211 ( \u0177_i - y_i )\u00B2"}
          </div>
          <p className="text-slate-400 text-xs">
            Here, m represents the number of training samples, y_i is the actual exam score, and y_pred_i is the predicted score.
          </p>
        </div>

        {/* Section 3 */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-8 backdrop-blur-sm">
          <h3 className="flex items-center space-x-2 text-xl font-bold text-white mb-4">
            <BookOpen className="h-5 w-5 text-indigo-400" />
            <span>3. Parameter Update Equations (Gradient Descent)</span>
          </h3>
          <p className="text-slate-300 text-sm leading-6 mb-4">
            To minimize the cost function, gradient descent computes the partial derivatives of J(w, b) and adjusts the parameters at learning rate alpha:
          </p>
          <div className="rounded-lg bg-slate-950 p-4 font-mono text-indigo-300 text-sm space-y-2 text-center border border-slate-800/80 mb-4">
            <div>{"w \u2190 w - \u03B1 * [ X\u1D4F \u00B7 ( \u0177 - y ) / m ]"}</div>
            <div>{"b \u2190 b - \u03B1 * [ \u2211 ( \u0177_i - y_i ) / m ]"}</div>
          </div>
          <p className="text-slate-400 text-xs">
            We run this optimization iterate loop for $1,000$ steps until convergence is achieved.
          </p>
        </div>

        {/* Section 4 */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-8 backdrop-blur-sm">
          <h3 className="flex items-center space-x-2 text-xl font-bold text-white mb-4">
            <SparklesIcon className="h-5 w-5 text-indigo-400" />
            <span>4. Why No Libraries?</span>
          </h3>
          <p className="text-slate-300 text-sm leading-6">
            Implementing machine learning algorithms from scratch forces us to understand numerical issues 
            (such as singular covariance matrices, zero-variance standardizations, and learning rate instability). 
            By avoiding black-box dependencies, we demonstrate a mathematically rigorous approach to statistical modeling.
          </p>
        </div>
      </div>
    </div>
  );
};

// Simple inline helper icon for sparkles
const SparklesIcon = (props: React.SVGProps<SVGSVGElement>) => (
  <svg
    {...props}
    xmlns="http://www.w3.org/2000/svg"
    width="24"
    height="24"
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="2"
    strokeLinecap="round"
    strokeLinejoin="round"
  >
    <path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z" />
    <path d="m5 3 1 2.5L8.5 6 6 7 5 9.5 4 7 1.5 6 4 5 5 3Z" />
    <path d="m19 17 1 2.5 2.5.5-2.5 1-1 2.5-1-2.5-2.5-1 2.5-1 1-2.5Z" />
  </svg>
);
