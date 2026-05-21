FROM python:3.9

WORKDIR /app

COPY requirements.txt .

# Upgrade pip and increase timeout
RUN pip install --upgrade pip
RUN pip install --default-timeout=100 -r requirements.txt

COPY . .

CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "8000"]