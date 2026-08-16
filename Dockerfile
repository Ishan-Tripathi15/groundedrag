FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV CHROMA_DIR=/app/.chroma

ENTRYPOINT ["python", "cli.py"]
CMD ["--help"]
