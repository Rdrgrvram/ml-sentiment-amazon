FROM python:3.11-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /app/requirements.txt
COPY parte2/requirements.txt /app/parte2/requirements.txt
RUN pip install --no-cache-dir -r /app/parte2/requirements.txt
COPY . /app
EXPOSE 8501
CMD ["streamlit", "run", "parte2/app/streamlit_app.py", "--server.address=0.0.0.0"]
