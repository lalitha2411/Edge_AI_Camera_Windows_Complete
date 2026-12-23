# Edge AI Camera — Windows package

## Features
- Streamlit dashboard with image upload and webcam snapshot.
- YOLOv8n object detection filtered to person, cat and dog.
- Separate MobileNetV2-based CNN weather classifier (sunny/rainy/foggy).
- SQLite history stored in `outputs/edge_ai_history.db`.

## Install (Windows PowerShell)
Use 64-bit Python 3.11 if possible. From this folder:

```powershell
py -3.11 -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit, usually http://localhost:8501.
On first run, Ultralytics downloads `yolov8n.pt`; internet is needed for this. The model weights are not bundled in this ZIP.

## Train weather CNN
Add labelled images to these folders:
- `datasets/weather/sunny/`
- `datasets/weather/rainy/`
- `datasets/weather/foggy/`

Use varied and balanced images. Then run:

```powershell
python training\train_weather.py
```

The trained model is saved as `models/weather_cnn.pth`. Restart Streamlit after training.

## Important notes
- Weather prediction is unavailable until you provide images and train the CNN.
- This version processes uploaded images and webcam snapshots, not continuous live video.
- YOLOv8n uses pretrained COCO classes; only person/cat/dog are displayed.
- Weather labels are model estimates, not verified weather-station readings.
- Measure accuracy, FPS and latency on your own test set/device before reporting results.
- This is a Windows development version; Raspberry Pi deployment may need dependency and performance adjustments.
