FROM python:3.12-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app PIP_DISABLE_PIP_VERSION_CHECK=1

FROM base AS core-deps
COPY requirements/core.txt /tmp/core.txt
RUN pip install --no-cache-dir -r /tmp/core.txt

FROM core-deps AS core
COPY src/ src/

FROM core-deps AS worker-deps
COPY requirements/ml.txt /tmp/ml.txt
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/ml.txt

FROM worker-deps AS worker
COPY src/ src/

FROM base AS ui-deps
COPY requirements/ui.txt /tmp/ui.txt
RUN pip install --no-cache-dir -r /tmp/ui.txt

FROM ui-deps AS ui
COPY .streamlit/ .streamlit/
COPY src/ui/ src/ui/

FROM worker-deps AS training-deps
COPY requirements/training.txt /tmp/training.txt
RUN pip install --no-cache-dir -r /tmp/training.txt

FROM training-deps AS training
COPY src/ src/

FROM training-deps AS tests
COPY requirements/ui.txt requirements/test.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/ui.txt -r /tmp/test.txt
COPY .streamlit/ .streamlit/
COPY src/ src/
COPY tests/ tests/
CMD ["python", "-m", "pytest", "-q"]
