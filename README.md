# YOLO26n Road Damage and Hazard Detection

Fine-tune Ultralytics YOLO26n to detect six types of road damage and hazards in images. The archived Kaggle run reached **88.57% mAP@0.50** and **63.94% mAP@0.50–0.95** on its validation split.

## Pothole examples

![Three road images with potholes marked by blue class-0 bounding boxes](pothole-training-examples.jpg)

![Four additional road images with blue bounding boxes marking potholes](additional-pothole-examples.jpg)

These seven examples are cropped from the archived training batches. The blue boxes and class ID `0` are dataset annotations.

### Speed-breaker predictions

![YOLO26n speed-breaker predictions on a validation batch](val_batch0_pred.jpg)

## Dataset and labels

The training configuration identifies the [Road Damage 6-Class YOLO Dataset on Kaggle](https://www.kaggle.com/datasets/rahul1nexus/road-damage-6-class-yolo-dataset). The requested [RDD2022 dataset on Figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547) is a separate dataset reference. The figures and metrics below come from the six-class Kaggle split.

| YOLO ID | Class |
| --- | --- |
| 0 | pothole |
| 1 | crack |
| 2 | debris |
| 3 | manhole |
| 4 | speed_breaker |
| 5 | road_barricade |

## Run the notebook on Kaggle

1. Import [yolo26n.ipynb](yolo26n.ipynb), enable a GPU accelerator and Internet access, and attach the six-class dataset using **Add Input**. Run the GPU check and dependency installation cells. The archived run logged Ultralytics 8.4.224.
2. Find the dataset YAML under `/kaggle/input`. Set `YAML_INDEX` to the correct entry when multiple files appear. Confirm that the class names follow the order above.
3. Resolve the image paths and check the corresponding YOLO labels. The archived dataset used `images/train` and `images/valid` with parallel `labels/train` and `labels/valid` directories. Each box label contains a class ID followed by normalized center x, center y, width and height. Set `DATASET_ROOT`, `TRAIN_REL` or `VAL_REL` if the automatically resolved paths require correction. The notebook writes the resolved configuration to `/kaggle/working/road_damage_data.yaml`.
4. Fine-tune from `yolo26n.pt`. The notebook uses one GPU, 640 px input, batch size 8, up to 100 epochs and early-stopping patience of 20 epochs. Reduce the batch size if GPU memory is insufficient.
5. Validate the run's `best.pt` checkpoint on the validation split. The notebook prints the validation metrics and packages `best.pt` and, when available, `last.pt` into a downloadable ZIP.
6. Set `IMAGE_PATH` in the final cell to run inference at a confidence threshold of 0.25 and save the annotated image.

### Archived dual-GPU configuration

The reported experiment used [train_dualgpu.py](train_dualgpu.py), two Tesla T4 GPUs, global batch size 64, 640 px input, two data-loading workers, mixed precision, and seed 0. It was configured for up to 100 epochs and completed 95 in about 11 hours. The script checks checkpoint integrity and replaces its checkpoint ZIP atomically.

To run the dual-GPU script, first generate the dataset YAML using the notebook. Save the script into `/kaggle/working`, then run the following from a Kaggle terminal with two GPUs enabled. The deadline is a Unix timestamp in seconds and should fit the remaining session time.

```bash
cd /kaggle/working
python - <<'PY'
import json
import time
from pathlib import Path

run_dir = Path('/kaggle/working/road_damage_yolo26n_dualgpu')
config = {
    'model': 'yolo26n.pt',
    'data': '/kaggle/working/road_damage_data.yaml',
    'epochs': 100,
    'imgsz': 640,
    'workers': 2,
    'run_dir': str(run_dir),
    'zip_path': str(run_dir / 'road_damage_yolo26n_weights.zip'),
    'soft_deadline': time.time() + 11.5 * 3600,
}
Path('dualgpu_config.json').write_text(json.dumps(config, indent=2))
PY
python train_dualgpu.py dualgpu_config.json 64
```

## Validation results

Epoch 95 recorded the highest mAP@0.50–0.95 in the archived [metrics CSV](results.csv). The run configuration records a validation split. These values describe that split.

| Metric | Epoch 95 |
| --- | ---: |
| Box precision | 85.79% |
| Box recall | 84.71% |
| Box mAP@0.50 | 88.57% |
| Box mAP@0.50–0.95 | 63.94% |

### Learning curves

![Training and validation losses and detection metrics by epoch](results.png)

### Class-level evaluation

![Precision–recall curves by class](BoxPR_curve.png)

![Normalized validation confusion matrix](confusion_matrix_normalized.png)

See the [F1–confidence curves](BoxF1_curve.png) for the threshold trade-off and the [ground-truth labels](val_batch0_labels.jpg) for the prediction batch shown above.

## Run inference with the archived checkpoint

From the repository root, install Ultralytics and point the prediction command to your image.

```bash
python -m pip install ultralytics==8.4.224
yolo detect predict model=best.pt source=/path/to/road.jpg conf=0.25
```

The [trained checkpoint](best.pt) comes from the archived dual-GPU run. The exact training options are recorded in [args.yaml](args.yaml).
