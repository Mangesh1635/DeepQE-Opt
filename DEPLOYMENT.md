# DeepQE-Opt Deployment Guide

DeepQE-Opt has two deployable apps:

- `backend`: FastAPI API for translation, scoring, optimization, and feedback.
- `frontend`: React static web app.

## Backend

The backend is heavy because it loads:

- `facebook/nllb-200-distilled-600M`
- `paraphrase-multilingual-MiniLM-L12-v2`
- `bilstm_model.pth`

Use a service with enough memory. A free/low-memory instance may start slowly or fail during model loading.

### Required Backend Settings

Set these environment variables on the backend host:

```txt
ALLOWED_ORIGINS=https://your-frontend-domain.com
PORT=8000
```

For local development:

```txt
ALLOWED_ORIGINS=http://localhost:3000
PORT=8000
```

### Backend Start Command

From the `backend` folder:

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

For platforms that inject `$PORT`:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

### Docker Backend

From the `backend` folder:

```bash
docker build -t deepqe-opt-api .
docker run -p 8000:8000 -e ALLOWED_ORIGINS=http://localhost:3000 deepqe-opt-api
```

Health check:

```txt
GET /health
```

## Frontend

Set the frontend API URL before building:

```txt
REACT_APP_API_URL=https://your-backend-domain.com
```

Build command from the `frontend` folder:

```bash
npm install
npm run build
```

Deploy the generated `frontend/build` folder to any static hosting provider.

## Recommended Deployment Flow

1. Deploy the backend first.
2. Open `https://your-backend-domain.com/health` and confirm it returns `{"status":"ok"}`.
3. Set `REACT_APP_API_URL` in the frontend host to the backend URL.
4. Set backend `ALLOWED_ORIGINS` to the frontend URL.
5. Build and deploy the frontend.
6. Test Hindi and Marathi examples from the live frontend.

## Production Notes

- The first backend request may be slow because model loading and Hugging Face cache warmup are expensive.
- Keep `backend/venv`, `frontend/node_modules`, and generated cache folders out of deployment.
- Do not deploy `train-00000-of-00001.parquet`; it is not needed by the API.
- `feedback.csv` is local file storage. On many cloud hosts, local files are temporary. Use a database for durable production feedback.
