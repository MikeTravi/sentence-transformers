FROM python:3.12-slim
WORKDIR /app

COPY packages/common /packages/common
RUN pip install --no-cache-dir /packages/common

COPY projects/nova/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY projects/nova/app.py .

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
