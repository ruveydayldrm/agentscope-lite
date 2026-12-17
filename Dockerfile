FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
COPY sdk ./sdk
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000 8501
# Seed demo data once, then serve the API (8000) and the dashboard (8501).
CMD ["sh", "-c", "[ -f data/agentscope.db ] || python examples/run_demo.py; \
     uvicorn app.main:app --host 0.0.0.0 --port 8000 & \
     streamlit run app/dashboard.py --server.address 0.0.0.0 --server.port 8501 --server.headless true"]
