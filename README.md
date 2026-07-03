# EduPredict AI - Student Exam Score Prediction System

EduPredict AI is a production-quality, end-to-end educational machine learning system designed to predict a student's `Final_Exam_Score` using vectorized **Multiple Linear Regression implemented completely from scratch** (strictly using Python, NumPy, and Pandas, with no dependency on `scikit-learn` or any machine learning library).

The optimized model coefficients and standard scaling parameters are saved via a custom persistence pipeline and served through a FastAPI backend API, which connects to a React + TypeScript + TailwindCSS single-page visualization application.

---

## 📂 Project Folder Structure

```text
EduPredict-AI/
├── backend/                  # FastAPI Application Server
│   ├── Dockerfile            # Container definition for the API
│   ├── main.py               # API endpoints, validation, and analytics caching
│   └── test_backend.py       # API integration tests suite
├── frontend/                 # React SPA Client App
│   ├── src/
│   │   ├── components/       # UI Pages (Home, Prediction, About, Dashboard)
│   │   ├── App.tsx           # State routing router
│   │   └── index.css         # Tailwind directives
│   ├── Dockerfile            # Multi-stage production Nginx dockerfile
│   ├── vercel.json           # Vercel SPA routing rewrites rules
│   └── package.json          # Node dependencies definitions
├── ml/                       # Scratch ML Engine
│   ├── preprocessing.py      # Imputer, Scaler, Encoder, Splitter
│   ├── linear_regression.py  # Predict, Cost (MSE), Gradient, Descent loops
│   ├── train.py              # Parameter optimization trainer
│   ├── evaluation.py         # MSE, RMSE, MAE, R2 score generators
│   └── test_*.py             # Mathematical unit tests suites
├── data/                     # Dataset storage and preprocessed outputs
├── results/                  # Serialized weights, bias, scaler parameters, and plots
├── docker-compose.yml        # Multi-service local orchestrations config
├── render.yaml               # Render Blueprint web service config
├── requirements.txt          # Python requirements definitions
└── README.md                 # System overview documentation (This file)
```

---

## 📐 Machine Learning from Scratch: Mathematical Equations

1.  **Hypothesis Predictor Function:**
    $$\hat{y} = X\mathbf{w} + b$$
2.  **Mean Squared Error (MSE) Cost Function:**
    $$J(\mathbf{w}, b) = \frac{1}{2m} \sum_{i=1}^m \left(\hat{y}_i - y_i\right)^2$$
3.  **Parameter Update Derivatives:**
    $$\mathbf{w} \leftarrow \mathbf{w} - \alpha \frac{\partial J}{\partial \mathbf{w}} \quad , \quad b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$
    $$\frac{\partial J}{\partial \mathbf{w}} = \frac{1}{m} X^T (\mathbf{\hat{y}} - \mathbf{y}) \quad , \quad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^m (\hat{y}_i - y_i)$$

---

## 📊 Visual Diagnostics & Project Screenshots

Our custom machine learning engine generates visual telemetry plots directly in the `results/` folder:

### 1. Model Cost Convergence Training Curve
Shows how Batch Gradient Descent updates iteratively minimize the Mean Squared Error (MSE) cost:
![Cost Curve](results/cost_vs_iteration.png)

### 2. Actual vs. Predicted Scores Scatter Plot
Validates predictions on the test set split against ground truth values. High accuracy is centered tightly around the red line:
![Actual vs Predicted Scatter](results/actual_vs_predicted.png)

### 3. Residual Error Plot
Plots errors ($y_{actual} - y_{predicted}$) against predictions, showing homoscedasticity centered around 0:
![Residual Plot](results/residuals_plot.png)

---

## 🚀 Deployment Instructions

For comprehensive, step-by-step production setups, see our [Production Deployment Guide](docs/deployment_guide.md).

### Method 1: Deploying to Vercel (Frontend) & Render (Backend)

#### 1. Backend on Render:
1.  Connect your GitHub repository to [Render](https://render.com/).
2.  Render will auto-detect the `render.yaml` Blueprint file. Review and click **Apply Blueprint**.
3.  Your backend API will be live at `https://edupredict-backend.onrender.com/`.

#### 2. Frontend on Vercel:
1.  Import your repository into [Vercel](https://vercel.com/).
2.  Configure the root directory to `frontend/`.
3.  Set the **Environment Variable** `VITE_API_URL` to your Render backend URL (e.g. `https://edupredict-backend.onrender.com`).
4.  Vercel will compile and deploy your static build automatically.

---

### Method 2: Local Container Deployment (Docker Compose)
To build and spin up the complete containerized network locally in a single command:

1.  Navigate to the repository root and run:
    ```bash
    docker compose up --build -d
    ```
2.  **Access points:**
    *   **React Frontend Dashboard:** [http://localhost:3000/](http://localhost:3000/)
    *   **FastAPI Backend API:** [http://localhost:8080/](http://localhost:8080/)

---

## 🧪 Testing Suites

*   **Run all machine learning unit tests:**
    ```bash
    python3 -m unittest discover -s ml/
    ```
*   **Run API integration tests:**
    ```bash
    python3 -m unittest backend/test_backend.py
    ```
# Predict-Final-Exam-Mark-ML
