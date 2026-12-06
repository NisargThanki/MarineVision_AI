# MarineVision AI 🌊

An AI-powered underwater marine debris detection and analysis application built using Faster R-CNN with a ResNet50 FPN backbone and PyTorch.

## Project Overview

MarineVision AI is designed to detect and identify marine debris in underwater images. It combines deep learning-based object detection with AI-assisted image analysis through an interactive Streamlit web application.

## Technology Stack

- Python
- PyTorch
- Torchvision
- Faster R-CNN
- ResNet50 FPN
- TorchMetrics (mAP evaluation)
- OpenRouter API (`nvidia/nemotron-3.5-super-vl:free` vision model)
- Streamlit
- Pandas
- Pillow

## Dataset

This project uses the **SeaClear Marine Debris Dataset**.

- 8,610 images
- 31,555 annotations
- 40 object categories
- COCO annotation format

The original dataset is not included in this repository.

Source: [SeaClear Marine Debris Detection & Segmentation Dataset (4TU.ResearchData)](https://doi.org/10.4121/4f1dff25-e157-4399-a5d4-478055461689), CC BY 4.0.

## Model and Results

- 12 selected categories (plus background), 5,520 training / 1,183 validation / 1,184 test images
- Fine-tuned from COCO-pretrained weights for 22 epochs; best checkpoint at **epoch 7** (validation loss 0.2438)
- Test results: **mAP 0.570**, mAP@50 0.821, mAP@75 0.653, mAR@100 0.650

## AI Model Integration

The detector output and the image are sent to a vision-language model (`nvidia/nemotron-3.5-super-vl:free` through OpenRouter), which adds an environmental analysis: visible objects, environmental observations, potential impacts, marine risks, cleanup suggestions and an overall assessment. This was tested on 20 fixed test images (20/20 successful); results are in `results/marinevision_openrouter_20_image_results.json`.

The API key is not stored in the repository. Set it as an environment variable `OPENROUTER_API_KEY` for the notebook, or in `.streamlit/secrets.toml` for the app.

## Project Structure

```text
MarineVision_AI/
├── app.py
├── src/
│   ├── ai_analysis.py
│   ├── dataset_gallery.py
│   ├── detection.py
│   └── model_loader.py
├── notebooks/
│   ├── MarineVision_AI_Final.ipynb
│   └── MarineVision_AI_Final.pdf
├── models/
│   └── fresh_22_epochs/
├── results/
├── MarineVision_AI_Project_Report.pdf
├── MarineVision_AI_Presentation_Final.pptx
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/NisargThanki/MarineVision_AI.git
cd MarineVision_AI
```

Create a virtual environment:

```bash
python -m venv marinevision_env
```

Activate it on Windows:

```powershell
.\marinevision_env\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install a compatible PyTorch and Torchvision build for your CPU or CUDA environment if required.

## Trained Model Checkpoints

The trained Faster R-CNN checkpoints are distributed separately because of their large file sizes.

**Download the trained models:**

[MarineVision AI – Trained Model Checkpoints (Release v1.0.0)](https://github.com/NisargThanki/MarineVision_AI/releases/tag/1.0.0)

Download `fresh_22_epochs.rar` from the release assets and extract it using WinRAR or 7-Zip.

Place the extracted files inside:

```text
models/
└── fresh_22_epochs/
    ├── marinevision_best_val_loss.pth
    ├── marinevision_latest.pth
    └── training_history.csv
```

The application uses `marinevision_best_val_loss.pth` by default.

## Run the Application

After installing dependencies and placing the trained checkpoint in the correct location, run:

```bash
streamlit run app.py
```

## Project Results

Evaluation metrics, experimental results, dataset analysis and sample prediction outputs are available in the `results/` directory.

The final training notebook (`MarineVision_AI_Final.ipynb`) and its PDF export are available in the `notebooks/` directory. The project report is `MarineVision_AI_Project_Report.pdf`.

## License

Dataset and third-party image usage remain subject to their respective licenses and terms.