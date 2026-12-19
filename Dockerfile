FROM python:3.12-slim
WORKDIR /srv
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY app app
COPY reports/scorecard_table_v2.csv reports/cutoff_v2.json reports/fairness_v2.json reports/
COPY data/sample_applicants.csv data/
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
