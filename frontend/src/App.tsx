import { useState } from "react";
import { Navbar } from "./components/Navbar";
import { Home } from "./components/Home";
import { Prediction } from "./components/Prediction";
import { Dashboard } from "./components/Dashboard";
import { About } from "./components/About";

function App() {
  const [currentPage, setCurrentPage] = useState<"home" | "prediction" | "about" | "dashboard">("home");
  
  // Default to running local FastAPI port 8080, fallback dynamically configurable in UI header settings or VITE_API_URL env setting
  const [apiUrl, setApiUrl] = useState<string>(
    import.meta.env.VITE_API_URL || "http://127.0.0.1:8080"
  );

  const renderPage = () => {
    switch (currentPage) {
      case "home":
        return <Home setCurrentPage={setCurrentPage} />;
      case "prediction":
        return <Prediction apiUrl={apiUrl} />;
      case "dashboard":
        return <Dashboard apiUrl={apiUrl} />;
      case "about":
        return <About />;
      default:
        return <Home setCurrentPage={setCurrentPage} />;
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 flex flex-col justify-between">
      <div>
        <Navbar 
          currentPage={currentPage} 
          setCurrentPage={setCurrentPage} 
          apiUrl={apiUrl} 
          setApiUrl={setApiUrl} 
        />
        <main className="mx-auto max-w-7xl">
          {renderPage()}
        </main>
      </div>
      
      {/* Footer */}
      <footer className="border-t border-slate-900 bg-slate-950 py-6 text-center">
        <p className="text-xs text-slate-500">
          EduPredict AI &copy; {new Date().getFullYear()} - Student Final Exam Score Prediction System. 
          Crafted from first principles.
        </p>
      </footer>
    </div>
  );
}

export default App;
