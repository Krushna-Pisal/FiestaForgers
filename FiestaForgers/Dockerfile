# MedFederate image (used for hospital nodes, coordinator, API and dashboard)
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
COPY requirements.txt requirements-dp.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir --no-deps -r requirements-dp.txt
COPY medfed ./medfed
COPY api ./api
COPY dashboard ./dashboard
COPY experiments ./experiments
COPY results ./results
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
