import React from "react";
import { GraduationCap, Home, BarChart2, BookOpen, Settings } from "lucide-react";

interface NavbarProps {
  currentPage: string;
  setCurrentPage: (page: "home" | "prediction" | "about" | "dashboard") => void;
  apiUrl: string;
  setApiUrl: (url: string) => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  currentPage,
  setCurrentPage,
  apiUrl,
  setApiUrl,
}) => {
  const [showSettings, setShowSettings] = React.useState(false);

  return (
    <header className="sticky top-0 z-50 w-full border-b border-slate-800 bg-slate-900/80 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
        {/* Logo */}
        <div 
          className="flex cursor-pointer items-center space-x-2 transition hover:opacity-90"
          onClick={() => setCurrentPage("home")}
        >
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-indigo-600 shadow-lg shadow-indigo-500/30">
            <GraduationCap className="h-6 w-6 text-white" />
          </div>
          <span className="text-xl font-bold bg-gradient-to-r from-white via-slate-200 to-indigo-400 bg-clip-text text-transparent">
            EduPredict AI
          </span>
        </div>

        {/* Navigation */}
        <nav className="hidden md:flex items-center space-x-1">
          <button
            onClick={() => setCurrentPage("home")}
            className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium transition ${
              currentPage === "home"
                ? "bg-slate-800 text-white"
                : "text-slate-400 hover:bg-slate-800/50 hover:text-white"
            }`}
          >
            <Home className="h-4 w-4" />
            <span>Home</span>
          </button>
          <button
            onClick={() => setCurrentPage("prediction")}
            className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium transition ${
              currentPage === "prediction"
                ? "bg-slate-800 text-white"
                : "text-slate-400 hover:bg-slate-800/50 hover:text-white"
            }`}
          >
            <GraduationCap className="h-4 w-4" />
            <span>Predictor</span>
          </button>
          <button
            onClick={() => setCurrentPage("dashboard")}
            className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium transition ${
              currentPage === "dashboard"
                ? "bg-slate-800 text-white"
                : "text-slate-400 hover:bg-slate-800/50 hover:text-white"
            }`}
          >
            <BarChart2 className="h-4 w-4" />
            <span>Dashboard</span>
          </button>
          <button
            onClick={() => setCurrentPage("about")}
            className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium transition ${
              currentPage === "about"
                ? "bg-slate-800 text-white"
                : "text-slate-400 hover:bg-slate-800/50 hover:text-white"
            }`}
          >
            <BookOpen className="h-4 w-4" />
            <span>About</span>
          </button>
        </nav>

        {/* Settings/API URL */}
        <div className="relative">
          <button
            onClick={() => setShowSettings(!showSettings)}
            className="flex items-center justify-center p-2 rounded-lg border border-slate-800 bg-slate-900 hover:bg-slate-800 hover:text-white transition text-slate-400"
            title="Configure Backend Connection"
          >
            <Settings className="h-5 w-5" />
          </button>
          {showSettings && (
            <div className="absolute right-0 mt-2 w-80 rounded-xl border border-slate-800 bg-slate-900 p-4 shadow-xl shadow-black/60 ring-1 ring-black ring-opacity-5">
              <h3 className="text-sm font-semibold text-white mb-2">Backend Connection</h3>
              <p className="text-xs text-slate-400 mb-3">
                Specify the port and URL of your local FastAPI application server.
              </p>
              <div className="space-y-2">
                <label className="text-xs font-semibold text-slate-300">API Endpoint URL</label>
                <input
                  type="text"
                  value={apiUrl}
                  onChange={(e) => setApiUrl(e.target.value)}
                  className="w-full rounded-lg border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-slate-200 focus:border-indigo-500 focus:outline-none"
                  placeholder="e.g. http://localhost:8000"
                />
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
