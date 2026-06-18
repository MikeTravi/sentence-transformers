FROM python:3.12-slim
WORKDIR /app

COPY packages/common /packages/common
COPY packages/ml-models /packages/ml-models
RUN pip install --no-cache-dir /packages/common /packages/ml-models

COPY projects/nova/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY projects/nova/app.py projects/nova/whisky_service.py projects/nova/utils.py projects/nova/migrate.py ./
COPY projects/nova/migrations ./migrations/
COPY projects/nova/models ./models/

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
