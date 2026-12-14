FROM python:3.12-slim

WORKDIR /app
# CPU-only PyTorch: the assistant never needs a GPU, and the default
# wheels would add several gigabytes of GPU libraries to the image.
RUN pip install --no-cache-dir torch==2.15.0 \
        --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY src ./src
# Editable, so that the project's folders stay where the code expects them.
RUN pip install --no-cache-dir -e .

# Download the embedding model while building, so a container never
# depends on reaching Hugging Face when it starts.
ENV HF_HOME=/app/models
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1

COPY data ./data
RUN useradd --uid 10001 meridian && mkdir runs && chown meridian runs
USER meridian
ENV SERVICE_HOST=0.0.0.0
EXPOSE 8000
CMD ["python", "-m", "meridian.service", "run"]
