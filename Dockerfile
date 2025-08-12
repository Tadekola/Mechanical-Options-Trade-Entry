# Base image
FROM python:3.11-slim as base

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONFAULTHANDLER=1 \
    PYTHONHASHSEED=random \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=100 \
    POETRY_VERSION=1.6.1

# Install Poetry
RUN pip install "poetry==$POETRY_VERSION"

# Copy pyproject.toml and poetry.lock
COPY pyproject.toml poetry.lock* ./

# Install dependencies without dev dependencies
RUN poetry config virtualenvs.create false \
    && poetry install --no-dev --no-interaction --no-ansi

# Development image
FROM base as dev

# Install dev dependencies
RUN poetry install --no-interaction --no-ansi

# Copy the whole project
COPY . .

# Production image
FROM base as prod

# Copy the whole project
COPY . .

# Run API
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Test image
FROM base as test

# Install test dependencies
RUN poetry install --no-interaction --no-ansi

# Copy the whole project
COPY . .

# Run tests
CMD ["pytest", "tests/"]
