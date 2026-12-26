#!/bin/sh
set -e

echo "Checking model weights..."

python -m scripts.download_scrfd_weights
python -m scripts.download_arcface_weights

echo "Weights ready. Starting application..."
exec "$@"