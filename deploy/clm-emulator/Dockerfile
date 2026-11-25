FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
RUN pip install fastapi==0.165.0 uvicorn==0.54.0 httpx==0.28.1 \
    && useradd --create-home --uid 10001 app
WORKDIR /app
COPY app.py .
USER app
EXPOSE 8700
HEALTHCHECK --interval=15s --timeout=5s --retries=3 --start-period=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8700/healthz')"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8700"]
