# =============================================================================
# GalleryKeeper Serving API — Dockerfile for NVIDIA Jetson Nano
# =============================================================================
#
# This image is based on NVIDIA's L4T (Linux for Tegra) ML container,
# which includes CUDA, cuDNN, TensorRT, and Python3 pre-installed.
#
# IMPORTANT: This image is ARM64 (aarch64) only — it will NOT build on x86.
# It is designed to run on Jetson Nano (JetPack 4.6.x or 5.x).
#
# Build:
#   docker build -f Dockerfile -t gallerykeeper-api .
#
# Run:
#   docker run --runtime nvidia -p 8000:8000 gallerykeeper-api
#
# =============================================================================

# --- Choose the right base image for your JetPack version ---
#
# JetPack 4.6.x (Jetson Nano original, CUDA 10.2):
#   FROM nvcr.io/nvidia/l4t-ml:r32.7.1-py3
#
# JetPack 5.x (Jetson Orin Nano, CUDA 11.4):
#   FROM nvcr.io/nvidia/l4t-ml:r35.2.1-py3
#
# Check your JetPack version:  cat /etc/nv_tegra_release
# Check available images:      https://catalog.ngc.nvidia.com/orgs/nvidia/containers/l4t-ml

FROM nvcr.io/nvidia/l4t-ml:r32.7.1-py3

WORKDIR /app

# Install FastAPI and dependencies
# Note: onnxruntime-gpu, numpy, pillow are already in the L4T image
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy application code and model
COPY app/ ./app/
COPY models/ ./models/

EXPOSE 8000

# Health check — used by docker-compose and orchestrators
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Start the API server
# --workers 1 : Jetson Nano has limited RAM (4GB), one worker is safer
CMD ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
