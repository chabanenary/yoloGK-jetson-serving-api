# GalleryKeeper Serving API

Real-time **image content detection** via REST API using **YOLO11** on **NVIDIA Jetson Nano** (with GPU/CUDA and CPU fallback support).

Detects sensitive content in images with high accuracy and low latency, optimized for edge deployment on Jetson devices.

---

## Features

✅ **Interactive Web UI** — Browser-based image analysis with confidence slider  
✅ **Object Detection** — YOLO11 inference with detailed bounding boxes  
✅ **Batch Processing** — Analyze multiple images in a single request  
✅ **GPU Acceleration** — CUDA, TensorRT, or CPU automatic fallback  
✅ **REST API** — JSON request/response format  
✅ **Health Checks** — Kubernetes-ready liveness probes  
✅ **Class Names** — safe, sensitive (customizable per training)

---

## Quick Start

### Docker (Recommended)

```bash
# Build and run with GPU support
docker-compose up

# Access the UI
open http://localhost:8000

# Check API health
curl http://localhost:8000/health
```

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

For **Jetson Nano setup**, see [docs/JETSON_SETUP.md](docs/JETSON_SETUP.md).

---

## API Endpoints

### Web UI

```
GET /
```
Interactive dashboard for image analysis. Upload images, adjust confidence threshold, and view results in real-time.

---

### Detection (new)

#### Single Image

```
POST /detect
Parameters:
  - file: Image file (JPEG, PNG, WEBP)
  - confidence: float (0.0–1.0, default: 0.5)

Response:
{
  "filename": "example.jpg",
  "detections": [
    {
      "class": "sensitive",
      "class_id": 1,
      "confidence": 0.87,
      "bbox": [100.5, 150.2, 250.8, 320.1]
    }
  ],
  "count": 1
}
```

#### Batch Processing

```
POST /detect/batch
Parameters:
  - files: List of image files

Response:
{
  "results": [
    {
      "filename": "image1.jpg",
      "detections": [...],
      "count": 1
    },
    {
      "filename": "image2.jpg",
      "detections": [],
      "count": 0
    }
  ]
}
```

---

### Classification (legacy)

#### Single Image

```
POST /classify
Parameters:
  - file: Image file (JPEG, PNG, WEBP)
  - confidence: float (0.0–1.0, default: 0.5)

Response:
{
  "filename": "example.jpg",
  "classification": "sensitive",
  "confidence": 0.87,
  "detections": [
    {
      "class": "sensitive",
      "confidence": 0.87,
      "bbox": [100.5, 150.2, 250.8, 320.1]
    }
  ]
}
```

#### Batch Processing

```
POST /classify/batch
Parameters:
  - files: List of image files
  - confidence: float (0.0–1.0, default: 0.5)

Response:
{
  "results": [
    {
      "filename": "image1.jpg",
      "classification": "safe",
      "confidence": 1.0
    },
    {
      "filename": "image2.jpg",
      "classification": "sensitive",
      "confidence": 0.92
    }
  ],
  "summary": {
    "total": 2,
    "safe": 1,
    "sensitive": 1
  }
}
```

---

### Health & Diagnostics

#### Health Check

```
GET /health

Response:
{
  "status": "healthy",
  "model_loaded": true,
  "model_path": "models/gallerykeeper.onnx"
}
```

#### Device Info

```
GET /device

Response:
{
  "gpu_available": true,
  "available_providers": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
  "active_providers": ["TensorrtExecutionProvider"]
}
```

---

## Usage Examples

### Python Client

```python
import requests
from pathlib import Path

API_URL = "http://localhost:8000"
image_path = "path/to/image.jpg"

# Single image detection
with open(image_path, "rb") as f:
    response = requests.post(
        f"{API_URL}/detect",
        files={"file": f},
        params={"confidence": 0.5}
    )
    print(response.json())

# Check device info
device_info = requests.get(f"{API_URL}/device").json()
print(f"GPU Available: {device_info['gpu_available']}")
print(f"Active Provider: {device_info['active_providers']}")
```

See [client_example.py](client_example.py) for a complete CLI example.

### cURL

```bash
# Single image
curl -X POST http://localhost:8000/detect \
  -F "file=@image.jpg" \
  -F "confidence=0.5"

# Check health
curl http://localhost:8000/health
```

### Browser

Simply open [http://localhost:8000](http://localhost:8000) and use the interactive UI.

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `models/gallerykeeper.onnx` | Path to ONNX model |
| `LOG_LEVEL` | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR) |

### Docker

Customize in `docker-compose.yml`:

```yaml
environment:
  - MODEL_PATH=models/gallerykeeper.onnx
  - LOG_LEVEL=INFO
```

---

## Jetson Nano Deployment

### Prerequisites

- **NVIDIA Jetson Nano** (4GB–8GB recommended)
- **JetPack 4.6.x** (L4T r32.7.1) or **JetPack 5.x** (L4T r35.x)
- **Docker with nvidia runtime**
- **32GB+ SD card** or external storage

### Quick Deploy

```bash
# Verify GPU access
nvcc --version
nvidia-smi

# Build and deploy
docker-compose up -d

# Monitor logs
docker-compose logs -f
```

### Performance Tips

```bash
# Maximize performance (increases power draw)
sudo jetson_clocks

# Monitor GPU/CPU
jtop  # Install: sudo apt-get install -y python3-pip && pip3 install jetson-stats

# View power mode
sudo nvpmodel -q
```

For detailed Jetson setup, see [docs/JETSON_SETUP.md](docs/JETSON_SETUP.md).

---

## Model Output Format

### Bounding Boxes

Coordinates are in **corner format** `[x1, y1, x2, y2]`:
- `x1, y1`: Top-left corner (pixels)
- `x2, y2`: Bottom-right corner (pixels)

### Class Names

| class_id | class | Meaning |
|----------|-------|---------|
| 0 | safe | No sensitive content |
| 1 | sensitive | Sensitive content detected |

---

## Architecture

```
GalleryKeeper Serving API
├── app/
│   ├── main.py        # FastAPI routes + UI service
│   ├── model.py       # YOLO11 ONNX inference
│   ├── schemas.py     # Pydantic models
│   └── static/        # Web UI files
├── models/
│   └── gallerykeeper.onnx  # Pre-trained ONNX model
├── tests/             # Unit tests
├── docker-compose.yml # Docker orchestration
├── Dockerfile         # Container image
└── requirements.txt   # Python dependencies
```

### Inference Pipeline

1. **Preprocess** — Resize to 640×640, normalize to [0,1], CHW format
2. **Inference** — Run ONNX session (GPU/TensorRT/CPU)
3. **Postprocess** — Parse output, filter by confidence, convert bbox format
4. **Response** — JSON with detections, class names, and metadata

---

## Development

### Run Tests

```bash
# All tests
pytest tests/

# With coverage
pytest --cov=app tests/
```

### Format Code

```bash
# Black (code formatter)
black app/

# isort (import sorter)
isort app/

# Pylint (linter)
pylint app/
```

### Dependencies

See `requirements-dev.txt` for development tools:
```bash
pip install -r requirements-dev.txt
```

---

## Troubleshooting

### Model Not Loading

```bash
# Check model file exists
ls -lh models/gallerykeeper.onnx

# Check ONNX Runtime
python -c "import onnxruntime; print(onnxruntime.get_available_providers())"
```

### GPU Not Detected

```bash
# Check device/health endpoints
curl http://localhost:8000/device
curl http://localhost:8000/health

# Verify Docker GPU access
docker run --rm --runtime=nvidia nvidia/cuda:11.4.0-runtime-ubuntu20.04 nvidia-smi
```

### Slow Inference

- Increase power mode: `sudo jetson_clocks`
- Check active provider: `GET /device` (should be TensorRT or CUDA)
- Reduce image resolution or batch size
- Use lower confidence threshold to skip post-processing on low-conf detections

---

## Performance

Typical inference times on **Jetson Nano** (640×640 image):

| Provider | FP32 | INT8 |
|----------|------|------|
| TensorRT | ~80ms | ~40ms |
| CUDA | ~120ms | N/A |
| CPU | ~500ms | N/A |

*Actual times depend on image size, model complexity, and system load.*

---

## License

MIT License - see LICENSE file for details

---

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'feat: add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Submit a pull request with tests and documentation

---

## Support & Resources

- 📖 [Jetson Nano Setup Guide](docs/JETSON_SETUP.md) — Complete deployment instructions
- 🐍 [Python Client Example](client_example.py) — CLI tool for batch processing
- 📝 [API Documentation](http://localhost:8000/docs) — Auto-generated Swagger UI (when running locally)
- 🐛 [Issues](https://github.com/chabanenary/yoloGK-jetson-serving-api/issues) — Report bugs or request features

---

## Repository

**GitHub:** [chabanenary/yoloGK-jetson-serving-api](https://github.com/chabanenary/yoloGK-jetson-serving-api)

Built with ❤️ for edge AI on Jetson devices.
