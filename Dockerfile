FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m app && mkdir data && chown app:app data
COPY *.py ./
COPY web ./web
USER app
ENV PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
EXPOSE 8080
CMD ["python","-m","uvicorn","app:app","--host","0.0.0.0","--port","8080"]
