FROM python:3.12-slim
WORKDIR /app

COPY packages/common /packages/common
RUN pip install --no-cache-dir /packages/common

COPY projects/flavor_scoring/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY projects/flavor_scoring/flavor_scorer.py projects/flavor_scoring/app.py projects/flavor_scoring/flavor.csv ./

EXPOSE 8001
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
