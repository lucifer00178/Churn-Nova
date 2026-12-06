FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python train_model.py
ENV COOKIE_SECURE=1 PORT=8000
EXPOSE 8000
CMD gunicorn app:app --workers 2 --bind 0.0.0.0:${PORT} --timeout 60
