# Production Deployment Guide: EduPredict AI

This guide contains step-by-step instructions to compile, scale, and host the **EduPredict AI** student score predictor system in production environments.

---

## ☁️ Cloud Deployment: Vercel & Render (Recommended)

This scenario deploys the React frontend as static assets on **Vercel** and the FastAPI backend as a managed web service on **Render**.

### Step 1: Push Assets to Git
Ensure that you commit your serialized parameters files (`results/*.npy` and `data/*.npy`) to Git so the backend container can load them on startup.

### Step 2: Deploy Backend to Render
1.  Log in to [Render](https://render.com/) and navigate to the dashboard.
2.  Click **New** -> **Blueprint Route** (or simply select **Web Service** and link your GitHub repository).
3.  Render will parse the `render.yaml` file in the root directory and configure the environment:
    *   **Runtime:** Python
    *   **Build Command:** `pip install -r requirements.txt`
    *   **Start Command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
4.  Render exposes an address like `https://edupredict-backend.onrender.com/`. Use this as the endpoint target URL in the next step.

### Step 3: Deploy Frontend to Vercel
1.  Log in to [Vercel](https://vercel.com/) and click **Add New Project**.
2.  Select your GitHub repository.
3.  In the deployment settings, configure the following settings:
    *   **Framework Preset:** Vite
    *   **Root Directory:** `frontend/`
    *   **Build Command:** `npm run build`
    *   **Output Directory:** `dist`
4.  Add an **Environment Variable** matching your Render API URL:
    *   **Key:** `VITE_API_URL`
    *   **Value:** `https://edupredict-backend.onrender.com`
5.  Click **Deploy**. Vercel will compile the bundles and serve them via CDN.

---

## 🐳 Local Container Deployment (Docker Compose)
To build and spin up the complete containerized network locally in a single command:

1.  Navigate to the repository root and run:
    ```bash
    docker compose up --build -d
    ```
2.  **Access points:**
    *   **React Frontend Dashboard:** [http://localhost:3000/](http://localhost:3000/)
    *   **FastAPI Backend API:** [http://localhost:8080/](http://localhost:8080/)
    *   **Interactive Swagger API Docs:** [http://localhost:8080/docs](http://localhost:8080/docs)

---

## 🔒 Environment Configurations Checklists

The following environment variables are supported for local container orchestration:

| Env Parameter | Default Value | Description |
| :--- | :--- | :--- |
| `BACKEND_PORT` | `8080` | Host port mapped to backend container. |
| `FRONTEND_PORT` | `3000` | Host port mapped to Nginx web container. |
| `CORS_ORIGINS` | `*` | Comma-separated list of allowed origins. |
| `MODEL_DIR` | `/app/results` | Path to weights, bias and costs serialization files. |
| `DATA_DIR` | `/app/data` | Path to preprocessed datasets and features labels files. |

---

## 🔒 Nginx Reverse Proxy Setup (With SSL/TLS)

For public VPS hosting (e.g. AWS EC2, DigitalOcean), configure Nginx as a reverse proxy with SSL termination:

#### Sample Nginx Configuration File (`/etc/nginx/sites-available/edupredict`):
```nginx
server {
    listen 80;
    server_name edupredict.example.com;
    
    # Redirect all HTTP requests to HTTPS
    return 301 https://$host$request_uri;
}

server {
    listen 443 ssl http2;
    server_name edupredict.example.com;

    # SSL Certificates (managed by Certbot Let's Encrypt)
    ssl_certificate /etc/letsencrypt/live/edupredict.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/edupredict.example.com/privkey.pem;

    # Serve React SPA Frontend static files
    location / {
        proxy_pass http://127.0.0.1:3000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    # Route backend endpoints queries
    location /api/ {
        proxy_pass http://127.0.0.1:8080/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

---

## ⚡ Production Performance Scaling: Uvicorn Workers

In production containers, FastAPI performance can be optimized to utilize multi-core server processors using **Gunicorn with Uvicorn workers**.

Update the backend start instruction CMD inside `/backend/Dockerfile` to scale workers:
```dockerfile
# Start FastAPI using Gunicorn with Uvicorn workers
CMD ["gunicorn", "backend.main:app", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "-b", "0.0.0.0:8000"]
```
*(Make sure to add `gunicorn` to your requirements.txt file if deploying in this scaled worker format).*
