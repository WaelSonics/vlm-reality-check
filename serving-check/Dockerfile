# The small image: draw, ask, compare, and run with a saved reference file.
#   docker build -t serving-check .
# With the reference side (torch and Transformers, several GB):
#   docker build --build-arg EXTRA=[reference] -t serving-check .
FROM python:3.12-slim
ARG EXTRA=
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".${EXTRA}"
WORKDIR /data
ENTRYPOINT ["serving-check"]
