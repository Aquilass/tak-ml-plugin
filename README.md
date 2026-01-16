# TAK-ML Image Detection Plugin

ATAK plugin for real-time object detection using YOLOv8 and VisDrone models with TAK-ML integration.

## Features

- **Real-time Object Detection** - Live camera feed with bounding box overlay
- **Multiple Models Support**:
  - YOLOv8s (COCO 80 classes)
  - VisDrone (drone/UAV scenarios: pedestrian, car, truck, bus, etc.)
- **Depth Estimation** - MiDaS monocular depth for distance calculation
- **CoT Marker Integration** - Place detected objects on ATAK map with GPS coordinates
- **Fast Mode** - Toggle between 640x640 (accurate) and 320x320 (fast) inference
- **Adjustable Confidence Threshold** - Filter detections by confidence level
- **Detection List** - Select and manage detections before adding to map

## Requirements

- ATAK CIV 5.6.0 (Play Store version)
- Android device with camera
- Model files (download separately)

## Model Files

Download and place in `app/src/main/assets/`:

| Model | Size | Description |
|-------|------|-------------|
| yolov8s.onnx | 43MB | YOLOv8 small - 80 COCO classes |
| midas_small.onnx | 64MB | MiDaS depth estimation |
| visdrone.torchscript | 28MB | VisDrone - drone scenarios |

## Build

```bash
# Set JAVA_HOME
export JAVA_HOME="/path/to/android-studio/jbr"

# Build debug APK
./gradlew assembleCivDebug
```

Output APK: `app/build/outputs/apk/civ/debug/`

## Install

```bash
adb install -r app/build/outputs/apk/civ/debug/*.apk
```

## Usage

1. Open ATAK
2. Go to Tools > Image Detection
3. Select model from dropdown
4. Tap START to begin detection
5. Enable CoT checkbox to place markers on map

## UI Controls

| Control | Function |
|---------|----------|
| Model Spinner | Select detection model |
| Fast checkbox | Toggle 320x320 fast mode |
| CoT checkbox | Enable marker placement mode |
| Confidence slider | Set detection threshold |
| START | Begin camera detection |
| STOP | Stop detection |
| FILE | Load image from storage |
| CLR | Clear all markers |

## Architecture

```
Camera Frame → Rotate 270° → Letterbox → ML Inference
                                              ↓
                              ┌───────────────┴───────────────┐
                              ↓                               ↓
                        ONNX Runtime                   PyTorch Lite
                        (YOLOv8/MiDaS)                  (VisDrone)
                              ↓                               ↓
                              └───────────────┬───────────────┘
                                              ↓
                                        Detections
                                              ↓
                              ┌───────────────┴───────────────┐
                              ↓                               ↓
                      BoundingBox Overlay            MiDaS Depth + GPS
                                                          ↓
                                                    GeoPoint Calculation
                                                          ↓
                                                    CoT Marker → Map
```

## License

Apache 2.0
