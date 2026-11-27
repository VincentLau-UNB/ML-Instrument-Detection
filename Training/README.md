# Real-Time Aircraft Flight Instrument Detection

**TME-6015: AI/ML Workflow Design — Final Project**  
Vincent Lau | University of New Brunswick

A YOLO26n-based object detection pipeline for identifying and localizing six primary flight instruments in Cessna 172 cockpit images. The repository includes a configuration-driven Python training and evaluation pipeline, C#/.NET dataset preparation tools, and a real-time detection proof of concept for X-Plane 12.

The model returns a bounding box, class label, and confidence score for each detected instrument. Its intended downstream use is instrument-specific visual guidance in an AI-enabled flight training system.

## Repository structure

```text
ML-Instrument-Detection/
├── Training/                       # Python machine learning pipeline
│   ├── run.py                      # Unified command-line interface
│   ├── requirements.txt            # Python dependencies
│   └── configs/
│       └── default.yaml            # Default experiment configuration
├── Training-Dataset/               # Sample dataset images
└── FlightSimulator/                # C#/.NET supporting applications
    ├── SampleImageCollector/        # Image collection and geometric annotation
    ├── DatAnnotationViewer/         # Visual annotation inspection
    └── VirtualDesktopCaptureTest/   # Real-time detection prototype
```

Experiment outputs are stored in separate run directories under the configured output root (`Training/experiments/` in the examples below).

## Dataset

The dataset consists of 10,000 screenshots collected from X-Plane 12 at 1280 × 720 pixels. Camera position and orientation, lighting, outside views, and instrument indications were varied programmatically. Bounding boxes were generated using an automated 3D geometric annotation method and stored as normalized coordinates in NDJSON format.

| Class | Instrument |
| --- | --- |
| ASI | Airspeed Indicator |
| ATT | Attitude Indicator |
| ALT | Altimeter |
| HDG | Heading Indicator |
| TC | Turn Coordinator |
| VSI | Vertical Speed Indicator |

Each image contains all six instruments. The dataset assignments are fixed in the annotation metadata.

| Split | Images | Annotated instances |
| --- | ---: | ---: |
| Training | 8,000 | 48,000 |
| Validation | 1,000 | 6,000 |
| Test | 1,000 | 6,000 |
| **Total** | **10,000** | **60,000** |

- [Sample dataset (1,000 images)](https://github.com/VincentLau-UNB/ML-Instrument-Detection/tree/main/Training-Dataset)
- [Download the full dataset (10,000 images and two metadata files)](https://captainvincent.ftp.sh/Training.Dataset.zip)

The GitHub sample is provided for reference due to repository size constraints. Download and extract the full dataset to reproduce the reported experiment.

## Environment setup

The following environment was used for the reported training experiment:

| Component | Version / specification |
| --- | --- |
| Operating system | Ubuntu 24.04 |
| Python | 3.12.3 |
| PyTorch | 2.8.0 |
| CUDA | 12.8 |
| Ultralytics | 8.4.216 |
| GPU | NVIDIA RTX 4000 Ada |

### 1. Clone the repository

```bash
git clone https://github.com/VincentLau-UNB/ML-Instrument-Detection.git
cd ML-Instrument-Detection/Training
```

### 2. Install the Python dependencies

A virtual environment is recommended (Linux example):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

GPU-based training requires a compatible CUDA-enabled PyTorch installation. Use the experiment environment above when reproducing the reported results.

### 3. Configure the dataset and output paths

Open `configs/default.yaml` and update the following settings to match the local environment:

| Configuration key | Purpose |
| --- | --- |
| `dataset.images_dir` | Directory containing the extracted source images |
| `dataset.source_ndjson` | Path to the original dataset annotation file |
| `dataset.width`, `dataset.height` | Expected source image dimensions (1280 × 720) |
| `model.weights` | Pre-trained weights or checkpoint used for initialization |
| `training.device` | Computing device used for training |
| `output.root` | Root directory for experiment outputs |

The commands below assume that the output root is `experiments/`, relative to `Training/`. Adjust the run paths if a different output root is configured. Run all Python pipeline commands from the `Training/` directory.

## Configuration

The pipeline uses `configs/default.yaml` unless an alternative configuration is specified. The configuration is divided into the following sections:

| Section | Purpose |
| --- | --- |
| `dataset` | Source paths, annotation format, image dimensions, and inventory verification |
| `sampling` | Training, validation, and test subset fractions and sampling seed |
| `model` | Initial model weights and frozen Batch Normalization settings |
| `training` | Fine-tuning mode, optimizer, hyperparameters, device, and checkpoint settings |
| `augmentation` | Geometric, multi-image, HSV, and optional pixel-level augmentation |
| `evaluation` | Confidence thresholds, IoU matching, plots, and detection analysis settings |
| `output` | Experiment output directory |

### Reported training configuration

| Parameter | Value |
| --- | --- |
| Model | COCO-pre-trained YOLO26n |
| Fine-tuning mode | Full (backbone, neck, and detection head) |
| Optimizer | AdamW |
| Initial learning rate (`lr0`) | 0.001 |
| Weight decay | 0.0005 |
| Cosine learning rate (`cos_lr`) | Enabled |
| Final learning rate factor (`lrf`) | 0.01 |
| Warm-up epochs | 1 |
| Batch size | 16 |
| Input image size (`imgsz`) | 1280 |
| Rectangular training (`rect`) | Enabled |
| Automatic Mixed Precision (`amp`) | Enabled |
| Maximum epochs | 40 |
| Early stopping patience | 10 |
| Checkpoint interval (`save_period`) | 10 epochs |
| Random seed | 42 |
| Multi-scale training | Disabled |
| Mosaic and other geometric/multi-image augmentation | Disabled |
| Brightness augmentation | Mild |

The nominal batch size (`nbs`) controls gradient accumulation and weight-decay scaling. The pipeline also supports backbone-frozen and head-only fine-tuning. See the supplied YAML configuration for the complete settings.

## Training and evaluation

### Command overview

| Command | Purpose |
| --- | --- |
| `prepare` | Validate the dataset and generate a dataset manifest |
| `train` | Start a new training run |
| `resume` | Resume training from a saved checkpoint |
| `evaluate` | Calculate standard object detection metrics |
| `analyze` | Analyze detection errors, localization accuracy, and frame-level performance |
| `benchmark` | Measure single-frame inference latency |

### 1. Prepare the dataset (optional)

The `train` command automatically prepares the dataset according to the configuration. Use `prepare` separately if a fixed sampled subset needs to be preserved for controlled comparisons. A previously prepared dataset manifest can be reused through the `--manifest` argument.

### 2. Train the model

```bash
python run.py train --config configs/default.yaml \
    --mode full --name formal_nano_full
```

> **Important:** Ensure that no directory named `formal_nano_full` already exists under `experiments/`. The program terminates if the target run directory exists to prevent overwriting experiment data. Use a unique run name for each new experiment.

The run records its configuration, dataset assignments, training metrics, checkpoints, and environment information. The best and final checkpoints are saved as `weights/best.pt` and `weights/last.pt` within the run directory.

### 3. Evaluate on the validation set

```bash
python run.py evaluate --run experiments/formal_nano_full --split val
python run.py analyze --run experiments/formal_nano_full --split val
python run.py benchmark --run experiments/formal_nano_full --split val
```

Use validation results for checkpoint selection and confidence threshold optimization before performing the final test evaluation.

### 4. Evaluate on the independent test set

Once model selection and configuration are finalized:

```bash
python run.py evaluate --run experiments/formal_nano_full --split test --confirm-final-test
python run.py analyze --run experiments/formal_nano_full --split test --confirm-final-test
python run.py benchmark --run experiments/formal_nano_full --split test --confirm-final-test
```

The standard metric evaluation uses a minimum prediction confidence of 0.001. The reported application-specific analysis uses a validation-selected confidence threshold of approximately 0.8298 and an IoU matching threshold of 0.50.

## Model inference

Use the Ultralytics CLI to run inference with the trained PyTorch checkpoint. Replace `sample.png` with the path to a cockpit image.

```bash
yolo predict \
    model=experiments/formal_nano_full/weights/best.pt \
    source=sample.png \
    imgsz=1280 rect=True conf=0.8 device=0 save=True
```

`source` can also refer to a directory of images or a video file. Adjust `conf` to change the confidence threshold; use `conf=0.8298` for the threshold selected in the reported experiment. Annotated outputs are saved to the prediction output directory.

## Real-time desktop prototype

The `FlightSimulator/VirtualDesktopCaptureTest/` project is a Windows desktop proof of concept implemented using C#, WPF, .NET 10, and ONNX Runtime.

The trained YOLO26n model was exported to ONNX with a fixed input width of 1280 pixels and height of 736 pixels. The additional height accommodates the original 1280 × 720 frames with minimal padding.

The application workflow is:

```text
X-Plane 12 window capture
    -> Image preprocessing
    -> YOLO26n ONNX inference
    -> Confidence and class filtering
    -> Coordinate mapping to the original image
    -> Real-time bounding-box overlays
```

The prototype supports enabling and disabling individual instrument classes. The Python training framework is not required for ONNX inference in the .NET application. Refer to the project source for the application-specific build, model loading, and capture settings.

## Reported experiment results

Training completed after 12 epochs in approximately 17.2 minutes on the NVIDIA RTX 4000 Ada GPU. The best checkpoint was selected at epoch 2.

| Test metric | Result |
| --- | ---: |
| Precision | 0.99994 |
| Recall | 1.00000 |
| F1 score | 0.99997 |
| mAP50 | 0.995 |
| mAP75 | 0.995 |
| mAP50–95 | 0.995 |
| Complete-frame detection rate | 100% (1,000 / 1,000) |
| False positives / false negatives | 0 / 0 |
| Mean instrument-center localization error | 0.192 px |
| 95th percentile center localization error | 0.462 px |
| Mean single-frame processing latency | 12.405 ms |
| Estimated inference throughput | 80.6 FPS |

The mAP values reflect the AP calculation implementation used in the reported experiment. The complete-frame and error metrics use the validation-selected threshold of approximately 0.8298. The latency benchmark used FP16, batch size 1, 30 test images, three repetitions per image, and ten warm-up calls. It excludes image decoding, live capture, and visualization; the estimated throughput is not the measured frame rate of the complete desktop prototype.

## Scope and limitations

The model was trained and tested exclusively on simulated Cessna 172 cockpit images. Its performance on physical aircraft, different cockpit layouts, or other aircraft types has not been established. The desktop prototype demonstrates instrument localization only; AI instructional logic and mixed-reality guidance remain outside the implemented scope.

## References

- [Ultralytics YOLO26](https://doi.org/10.48550/arXiv.2606.03748)
- [Ultralytics validation documentation](https://docs.ultralytics.com/modes/val)
- [X-Plane — Laminar Research](https://www.x-plane.com/)
