FROM python:3.11-slim

WORKDIR /workspace

RUN pip install --no-cache-dir docker redis requests

COPY worker/templates /workspace/templates
COPY worker/executor /workspace/executor

CMD ["python", "-m", "executor.main"]
