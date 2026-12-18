# Fruit project website: FastAPI + the final model (CPU only) + all saved results.
# Build: docker build -t fruit-app .
# Run:   docker run -p 8000:8000 -v fruit-storage:/srv/storage fruit-app      Open: http://localhost:8000
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

# 1. dependencies first: this layer is cached and rebuilt only when the requirements change
COPY requirements-app.txt .
RUN pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-app.txt

# the ImageNet ResNet18 for the "is it a fruit?" gate is downloaded at build time, so the container needs no internet
ENV TORCH_HOME=/srv/torch
RUN python -c "from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)"

# 2. code, the weights of the final model (median seed), and what the website shows
COPY src/ src/
COPY app/ app/
COPY checkpoints/conf_sgd_strong_seed2.pt checkpoints/
COPY results/ results/
COPY data/test/ data/test/
COPY data/test_multi_fruit.csv data/
COPY EXPERIMENTS.md .

# 3. do not run as root; the prediction history lives in a volume so it survives restarts
#    (chmod: files copied from the laptop may be readable only by their owner)
RUN useradd --create-home appuser && mkdir -p /srv/storage && chown appuser /srv/storage \
 && chmod -R a+rX /srv/src /srv/app /srv/checkpoints /srv/results /srv/data /srv/EXPERIMENTS.md /srv/torch
USER appuser
VOLUME /srv/storage

ENV MODEL_RUN=conf_sgd_strong_seed2 THRESHOLD=0.8 GATE_THRESHOLD=0.003 STORAGE_DIR=/srv/storage
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
