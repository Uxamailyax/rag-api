FROM python:3.11

WORKDIR /code

ENV PIP_DEFAULT_TIMEOUT=1000

COPY requirements.txt .

# Install CPU torch first
RUN pip install torch==2.2.2+cpu \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install -r requirements.txt

COPY app ./app

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
