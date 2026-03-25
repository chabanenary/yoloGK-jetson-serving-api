"""
GalleryKeeper Model — ONNX inference with automatic GPU/CPU detection.

Supports:
  - CUDAExecutionProvider (Jetson Nano, NVIDIA GPU)
  - TensorrtExecutionProvider (if TensorRT is available)
  - CPUExecutionProvider (fallback)
"""

import logging
import numpy as np
import onnxruntime as ort
from PIL import Image

logger = logging.getLogger(__name__)

# Class names for GalleryKeeper model
CLASS_NAMES = ["safe", "sensitive"]


class GalleryKeeperModel:
    """
    Loads a YOLO11 ONNX model and runs inference.
    Automatically selects the best available provider (GPU > TensorRT > CPU).
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.session = None
        self.input_name = None
        self.input_shape = None

        self._load_model()

    def _load_model(self):
        """Load the ONNX model with the best available execution provider."""
        available = ort.get_available_providers()
        logger.info(f"Available ONNX providers: {available}")

        # Priority: TensorRT > CUDA > CPU
        if "TensorrtExecutionProvider" in available:
            providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            logger.info("Using TensorRT execution provider")
        elif "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            logger.info("Using CUDA execution provider")
        else:
            providers = ["CPUExecutionProvider"]
            logger.warning("No GPU available — falling back to CPU")

        try:
            self.session = ort.InferenceSession(self.model_path, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.input_shape = self.session.get_inputs()[0].shape
            active = self.session.get_providers()
            logger.info(f"Model loaded: {self.model_path}")
            logger.info(f"Active providers: {active}")
            logger.info(f"Input shape: {self.input_shape}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.session = None

    def is_loaded(self) -> bool:
        return self.session is not None

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """
        Resize and normalize an image for YOLO inference.

        YOLO expects: [batch, channels, height, width] with float32 values in [0, 1].
        """
        target_h = self.input_shape[2]
        target_w = self.input_shape[3]

        img = image.resize((target_w, target_h))
        img = np.array(img, dtype=np.float32) / 255.0

        # HWC → CHW
        img = np.transpose(img, (2, 0, 1))

        # Add batch dimension: CHW → BCHW
        img = np.expand_dims(img, axis=0)

        return img

    def postprocess(self, outputs, conf_threshold: float) -> list:
        """
        Parse YOLO output tensor into a list of detections.

        YOLO11 output shape: [1, num_classes + 4, num_detections]
          - First 4 rows: x_center, y_center, width, height
          - Remaining rows: class probabilities

        Returns a list of dicts with bbox, confidence, class_id and class name.
        """
        detections = []
        raw = outputs[0]  # shape: [1, 4 + num_classes, num_detections]

        if raw.ndim == 3:
            raw = raw[0]  # Remove batch dim → [4 + num_classes, num_detections]

        # Transpose to [num_detections, 4 + num_classes]
        raw = raw.T

        for detection in raw:
            # First 4 values are bbox: x_center, y_center, width, height
            bbox = detection[:4]

            # Remaining values are class probabilities
            class_probs = detection[4:]
            class_id = int(np.argmax(class_probs))
            confidence = float(class_probs[class_id])

            if confidence >= conf_threshold:
                # Convert center format to corner format: x1, y1, x2, y2
                x_center, y_center, w, h = bbox
                x1 = float(x_center - w / 2)
                y1 = float(y_center - h / 2)
                x2 = float(x_center + w / 2)
                y2 = float(y_center + h / 2)

                detections.append({
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "confidence": round(confidence, 3),
                    "class_id": class_id,
                    "class": CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id),
                })

        # Sort by confidence, highest first
        detections.sort(key=lambda d: d["confidence"], reverse=True)

        return detections

    def predict(self, image: Image.Image, conf_threshold: float = 0.5) -> list:
        """Run full inference pipeline: preprocess → inference → postprocess."""
        if not self.is_loaded():
            logger.error("Model not loaded — cannot run inference")
            return []

        input_tensor = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        return self.postprocess(outputs, conf_threshold)
