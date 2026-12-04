# LocateAnything Local

Locate objects in images and PDFs (page by page), with saved run history.

## Sources
- Online demo: https://huggingface.co/spaces/nvidia/LocateAnything
- Model used (nvidia/LocateAnything-3B): https://huggingface.co/nvidia/LocateAnything-3B
- Model source code (GitHub): https://github.com/NVlabs/Eagle/tree/main/Embodied
- Paper: https://arxiv.org/abs/2605.27365

## Requirements
- NVIDIA GPU (Ampere or newer, e.g. RTX 30/40 series) with a current driver
- Linux is the officially supported OS; on Windows use WSL2 (Ubuntu)
- Python 3.10 (the version the original demo uses)
- Disk space for the model download (several GB)

## Setup
    cd locate-local
    python3.10 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt
    python app.py

Open http://localhost:7860. The model downloads and loads on your first run.
If your GPU needs another CUDA build (RTX 50 series: use cu128), see https://pytorch.org/get-started/previous-versions/

Check the GPU is visible:

    python -c "import torch; print(torch.cuda.is_available())"

## Try the interface without a GPU
    pip install pypdfium2 Pillow
    python app.py --mock
Boxes in this mode are fake.

## History
Everything is stored in `history/` (SQLite database plus input and result images).
Back up or delete that folder as you like. Each run can be downloaded as a ZIP
with annotated pages, `detections.csv` and `run.json`.

## Tips
- Small text or objects on a page: raise "Model input detail" (needs more VRAM).
- Out of memory: keep detail at 1024 and close other GPU programs.

## Differences from the online demo
- New interface; video input and the decoding-trace animation are not included.
- The demo's upload of user data to a Hugging Face dataset is removed.

## License
The model is under the NVIDIA License: non-commercial (academic / non-profit research) use only.
