#!/usr/bin/env python3
"""
GalleryKeeper API Client — Example usage.

Scans a folder of images and classifies each one via the REST API.

Usage:
    python client_example.py /path/to/images
    python client_example.py /path/to/images --api http://192.168.1.50:8000
    python client_example.py /path/to/images --confidence 0.7
"""

import argparse
import os
import sys
from pathlib import Path

try:
    import requests
except ImportError:
    print("Install requests: pip install requests")
    sys.exit(1)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def classify_image(api_url: str, image_path: str, confidence: float) -> dict:
    """Send a single image to the API for classification."""
    with open(image_path, "rb") as f:
        response = requests.post(
            f"{api_url}/classify",
            files={"file": (os.path.basename(image_path), f, "image/jpeg")},
            params={"confidence": confidence},
            timeout=30,
        )
    response.raise_for_status()
    return response.json()


def scan_folder(api_url: str, folder_path: str, confidence: float):
    """Scan all images in a folder and print classification results."""

    # Check API health first
    try:
        health = requests.get(f"{api_url}/health", timeout=5)
        health.raise_for_status()
        print(f"API status: {health.json()['status']}\n")
    except requests.ConnectionError:
        print(f"ERROR: Cannot connect to API at {api_url}")
        print("Make sure the server is running: docker compose up")
        sys.exit(1)

    # Find images
    images = sorted([
        p for p in Path(folder_path).iterdir()
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    if not images:
        print(f"No images found in {folder_path}")
        sys.exit(0)

    print(f"Scanning {len(images)} images...\n")

    safe_count = 0
    sensitive_count = 0

    for img_path in images:
        try:
            result = classify_image(api_url, str(img_path), confidence)
            category = result["classification"]
            conf = result["confidence"]

            if category == "sensitive":
                sensitive_count += 1
                icon = "\u274c"  # red cross
            else:
                safe_count += 1
                icon = "\u2705"  # green check

            print(f"  {icon} {img_path.name:40s} {category.upper():12s} ({conf:.1%})")

        except Exception as e:
            print(f"  !! {img_path.name:40s} ERROR: {e}")

    print(f"\n{'='*60}")
    print(f"Results: {safe_count} safe, {sensitive_count} sensitive, {len(images)} total")


def main():
    parser = argparse.ArgumentParser(
        description="Scan images using GalleryKeeper API"
    )
    parser.add_argument("folder", help="Path to folder containing images")
    parser.add_argument(
        "--api", default="http://localhost:8000",
        help="API base URL (default: http://localhost:8000)"
    )
    parser.add_argument(
        "--confidence", type=float, default=0.5,
        help="Confidence threshold (default: 0.5)"
    )
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print(f"ERROR: {args.folder} is not a directory")
        sys.exit(1)

    scan_folder(args.api, args.folder, args.confidence)


if __name__ == "__main__":
    main()
