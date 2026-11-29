# BAIFCNE

Before-and-After Image Food Calories and Nutrition Estimation.

BAIFCNE estimates how much food was actually eaten from a before-meal and an
after-meal photograph. Each photo contains an HK$1 coin (2.55 cm diameter), which
provides an absolute scale and a camera-tilt estimate. A YOLOv8-seg model
segments the food, and a multimodal LLM estimates the consumed mass from the two
images, the segmentation masks, both tilt angles and the coin-derived scale. A
RAG layer retrieves USDA per-100 g nutrition values, and the calories and
macronutrients are computed deterministically from the estimated mass.

## Requirements

Use Python 3.11 or 3.12 in a conda environment created with that interpreter:

```bash
conda create -n baifcne python=3.11 pip -y
conda activate baifcne
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

```bash
conda activate baifcne
python -m pip install opencv-python
python -c "import cv2; print(cv2.__version__)"
python web/server.py --port 8765
```

## Quick start

```bash
# 1. Build the RAG index (once)
python scripts/build_vector_index.py

# 2. Measure one pair and print intake
python scripts/run.py data/raw/egg1.jpg data/raw/egg2.jpg auto

# 3. Generate a full report (LLM if configured)
python scripts/report.py data/raw/egg1.jpg data/raw/egg2.jpg auto --llm-correct

# 4. Start the web UI
python web/server.py --port 8765
```

## Evaluation

```bash
# Small ground-truth set from data/raw/evaluation.csv
python scripts/evaluate.py

# 26-pair geometric pipeline
python scripts/eval_test_img.py

# 26-pair LLM-assisted (two-angle) experiment
python scripts/llm_two_angle_probe.py

# Per-component probe for mixed dishes
python scripts/llm_separated_probe.py
```

Results are written to `output/`. The 26-pair experiment uses the files in
`tests/with coin/`.
