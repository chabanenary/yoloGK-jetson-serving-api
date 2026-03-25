# Jetson Nano Setup — Docker + GPU for GalleryKeeper API

## Prerequisites

- NVIDIA Jetson Nano (4GB recommended)
- JetPack SDK installed (4.6.x for original Nano, 5.x for Orin Nano)
- SD card with at least 32GB

## 1. Check your JetPack version

```bash
cat /etc/nv_tegra_release
# Example output: # R32 (release), REVISION: 7.1 → JetPack 4.6.1
```

This determines which L4T Docker base image to use:

| JetPack | L4T Release | Docker base image                    |
|---------|------------|--------------------------------------|
| 4.6.x   | r32.7.1    | nvcr.io/nvidia/l4t-ml:r32.7.1-py3   |
| 5.1.x   | r35.2.1    | nvcr.io/nvidia/l4t-ml:r35.2.1-py3   |

If your version is different, update the FROM line in the Dockerfile.

## 2. Verify GPU access

```bash
# Check that the GPU is detected
sudo nvpmodel -q       # Shows current power mode
sudo jetson_clocks      # Maximize performance (optional, increases power draw)

# Check CUDA
nvcc --version
# Should show CUDA 10.2 (JetPack 4.6) or 11.4 (JetPack 5.x)
```

## 3. Configure Docker for NVIDIA runtime

Docker must use the nvidia runtime to access the GPU inside containers.

```bash
# Check if nvidia runtime is available
docker info | grep -i runtime
# Should list: nvidia

# If not, the nvidia-container-runtime should already be installed
# via JetPack. If missing:
sudo apt-get update
sudo apt-get install -y nvidia-container-runtime

# Set nvidia as the DEFAULT runtime (recommended for Jetson)
sudo tee /etc/docker/daemon.json <<EOF
{
    "runtimes": {
        "nvidia": {
            "path": "nvidia-container-runtime",
            "runtimeArgs": []
        }
    },
    "default-runtime": "nvidia"
}
EOF

sudo systemctl restart docker
```

## 4. Verify Docker GPU access

```bash
# This should show GPU info from inside the container
docker run --rm --runtime nvidia nvcr.io/nvidia/l4t-ml:r32.7.1-py3 \
    python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"

# Expected output includes: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
```

## 5. Build and run GalleryKeeper API

```bash
# Clone the repo
git clone https://github.com/chabanenary/gallerykeeper-serving-api.git
cd gallerykeeper-serving-api

# Place your trained model in the models/ directory
cp /path/to/your/gallerykeeper.onnx models/gallerykeeper.onnx

# Build the container (this may take 5-10 minutes on Jetson)
docker compose up --build

# Or without docker-compose:
docker build -t gallerykeeper-api .
docker run --runtime nvidia -p 8000:8000 \
    -v $(pwd)/models:/app/models \
    gallerykeeper-api
```

## 6. Test the API

```bash
# Check health
curl http://localhost:8000/health

# Check GPU is being used
curl http://localhost:8000/device
# Expected: "gpu_available": true, "active_providers": ["CUDAExecutionProvider", ...]

# Classify an image
curl -X POST "http://localhost:8000/classify" \
    -F "file=@/path/to/test_image.jpg" \
    -F "confidence=0.5"

# 4. Ou scanne un dossier entier
python3 client_example.py ~/Photos --api http://localhost:8000

# Interactive Swagger docs
# Open in browser: http://<jetson-ip>:8000/docs
```

## 7. Export your model to ONNX (if not done already)

On your development machine (not the Jetson — it's faster elsewhere):

```bash
pip install ultralytics
python3 -c "
from ultralytics import YOLO
model = YOLO('path/to/your/gallerykeeper_best.pt')
model.export(format='onnx', imgsz=640, simplify=True)
"
```

Then copy the .onnx file to the Jetson:

```bash
scp gallerykeeper_best.onnx jetson@<jetson-ip>:~/gallerykeeper-serving-api/models/gallerykeeper.onnx
```

## 8. Performance tips for Jetson Nano

### Maximize clocks
```bash
sudo nvpmodel -m 0          # MAXN mode (max performance, max power)
sudo jetson_clocks           # Lock clocks to max frequency
```

### Monitor GPU usage
```bash
sudo tegrastats
# Shows GPU%, CPU%, RAM, temperature in real time
```

### Memory management
Jetson Nano has only 4GB RAM shared between CPU and GPU.
- Use --workers 1 in uvicorn (set in Dockerfile)
- Close the desktop GUI if running headless: sudo systemctl set-default multi-user.target
- Disable swap if you have enough RAM, or increase it:
  ```bash
  sudo fallocate -l 4G /var/swapfile
  sudo chmod 600 /var/swapfile
  sudo mkswap /var/swapfile
  sudo swapon /var/swapfile
  ```

### Use TensorRT for faster inference (optional)
If onnxruntime detects TensorRT, it will use it automatically.
First inference will be slower (TensorRT builds an optimized engine),
subsequent inferences will be significantly faster.
