# Image Segmentation using Pretrained Mask R-CNN

## 📌 Project Overview

This project performs **instance segmentation** using a pretrained **Mask R-CNN (ResNet-50 FPN)** model from `torchvision`. For each detected object, it predicts a bounding box, class label, confidence score and pixel-level mask. The model is pretrained on COCO, so no training is required.

## 🎯 Objectives

- Understand how images are represented as arrays
- Run inference with a pretrained Mask R-CNN
- Filter detections using a confidence threshold
- Visualise masks, boxes and labels

## 🛠️ Technologies and Libraries

| Library | Purpose |
|---|---|
| PyTorch, Torchvision | Model and inference |
| NumPy | Image arrays and mask blending |
| Matplotlib | Visualisation and saving output |
| Pillow | Image loading |
| OpenCV | Imported only for the setup check |
| ipykernel | Running the notebook |

## 📁 Project Structure

```text
image-segmentation/
├── images/             # Input images
├── outputs/            # Segmentation results
├── .gitignore
├── README.md
├── requirements.txt    # Dependencies
├── segment.ipynb       # Step-by-step notebook
├── segmentation.py     # Command-line script
└── verify_setup.py     # Environment check
```

## ⚙️ Installation and Setup

```bash
git clone https://github.com/chauhanprincy/image-segmentation.git
cd image-segmentation
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
# source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
python verify_setup.py
```

## ▶️ How to Run

```bash
python segmentation.py images/traffic.jpg
```

| Argument | Default | Description |
|---|---|---|
| `image` | Required | Input image path |
| `--threshold` | `0.5` | Keep detections scoring above this |
| `--out` | `outputs/<name>_seg.png` | Output path |

Pretrained weights download automatically on the first run. Inference currently runs on the CPU.

You can also open `segment.ipynb` in VS Code with the `.venv` kernel and run the cells in order.

## 🔄 Workflow

```mermaid
flowchart TD
    A[Input image] --> B[Convert to RGB tensor]
    B --> C[Mask R-CNN inference]
    C --> D[Filter by score threshold]
    D --> E[Convert masks to binary]
    E --> F[Draw masks, boxes and labels]
    F --> G[Save output image]
```

## 📊 Output and Screenshots

| Input | Output |
|---|---|
| ![Traffic input](images/traffic.jpg) | ![Traffic output](outputs/traffic_seg.png) |
| ![Street input](images/street.png) | ![Street output](outputs/street.png) |

The saved outputs may use a different threshold from the default, so your results can show more or fewer objects.

## 🚀 Future Improvements

- Add GPU support
- Process multiple images or video
- Evaluate using IoU and mAP
- Fine-tune on a custom dataset
- Build a web interface
