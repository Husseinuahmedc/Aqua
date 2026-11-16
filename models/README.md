# Detector weights

The current application expects the official pretrained Ultralytics YOLO11n detection checkpoint at `models/yolo11n.pt`.

Weights are downloaded separately and are excluded from ordinary source commits. Follow [YOLO setup](../YOLO_SETUP.md) to obtain and verify the file. The expected SHA-256 is recorded in [yolo11n.sha256](yolo11n.sha256).

Source: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt

This is a COCO-pretrained baseline. No project-specific fine-tuning or flood-person accuracy is established. The current adapter uses CPU inference. Upstream model and library licenses apply.
