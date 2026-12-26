# FID Lab

Measures how realistic AI-generated images are (FID, KID, CMMD), with a local web app, a Mac wrapper, an AI-image detector and a camera recognition tab.

- `fid_tester.py`: command-line scorer (usage at the top of the file)
- `app.py`, `static/`: web app, `python app.py`, then open http://localhost:8765
- `vision.py`, `aidetect.py`: Recognize and AI check tabs
- `macapp/`: Mac app source and build script
- `tools/`: dataset download, training and evaluation scripts
- `sample_data/`: small synthetic images to try the scorer on
- `data/`: published results only

## Install

```
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart opencv-python onnxruntime huggingface_hub  # web app and tools
```

## Not included

About 43 GB of datasets, face images, cached features and model weights are left out because of their size and because several sources do not clearly allow redistribution. `data/aidetect_data/sources.json` and `data/reference_sets/*/sources.json` list where they came from. Without them, the AI check and Recognize tabs and parts of the benchmarks will not fully work, and the tests that need them are skipped or fail.
