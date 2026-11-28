#!/bin/bash
# Face-QA models for --auto-qa / mac16-qa (CPU, OpenCV dnn). Resumable downloads.
#   ArcFace ResNet100 (ONNX Model Zoo, listed Apache-2.0)  ~261 MB
#   YuNet face detector (OpenCV Zoo, MIT)                   ~0.2 MB
# Not used: insightface buffalo_l weights (non-commercial research licence).
set -e
cd "$(dirname "$0")/../weights"
curl -L -C - -o arcfaceresnet100-8.onnx \
  https://huggingface.co/onnxmodelzoo/arcfaceresnet100-8/resolve/main/arcfaceresnet100-8.onnx
curl -L -C - -o face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
ls -la arcfaceresnet100-8.onnx face_detection_yunet_2023mar.onnx
