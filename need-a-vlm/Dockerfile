FROM python:3.12-slim
WORKDIR /app
# torch for the processor only. Remove this line to get the GPU build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[model]"
WORKDIR /data
ENTRYPOINT ["need-a-vlm"]
