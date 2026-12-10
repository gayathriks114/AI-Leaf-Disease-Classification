# AgroVision AI — Plant Disease Image Classification System

Full-stack **AI-Based Plant Disease Image Classification Website** built for **Agriculture**, **Crop Health**, and **PlantVillage** image-based crop disease recognition, featuring **Native Kannada (ಕನ್ನಡ) & Hindi (हिन्दी) Voice Output Solutions**.

---

## Key Features

- **1. Agriculture**: Precision foliar diagnostics for field and greenhouse scouting (Tomato, Potato, Bell Pepper).
- **2. Crop Health (5 Classes)**:
  1. **Healthy** — Optimal chlorophyll pigmentation, no lesions
  2. **Early Blight** (*Alternaria solani*) — Concentric target-ring brown lesions with yellow halos
  3. **Late Blight** (*Phytophthora infestans*) — Large irregular water-soaked olive-grey to dark blotches
  4. **Leaf Mold** (*Passalora fulva*) — Diffuse pale-to-bright yellow chlorotic patches with olive mold centers
  5. **Bacterial Spot** (*Xanthomonas* spp.) — Numerous small scattered dark water-soaked specks
- **3. PlantVillage Image Recognition**:
  - PyTorch `PlantDiseaseNet` (4-block CNN + 12-feature agronomic pathology fusion)
  - Side-by-side **Original Leaf Input** vs. **AI Symptom Overlay** (leaf boundary, chlorosis, and lesion segmentation)
  - Interpretable leaf metrics (Healthy Green %, Chlorosis %, Necrosis %, Water-Soaked %, Excess Green Index ExG, Pinpoint Spot Count)
- **Multilingual Local Voice Output (ಕನ್ನಡ, हिन्दी, English)**:
  - Pre-built offline native MP3 audio clips (`kn-IN-SapnaNeural`, `hi-IN-SwaraNeural`, `en-IN-NeerjaNeural`) for all 5 classes
  - Live Kannada, Hindi, and English diagnosis & action scripts, auto-speak toggle, speed selector (`0.85x`, `1.0x`, `1.15x`), and browser speech / SAPI fallback
- **Input & Scouting Modes**: Drag-and-drop upload, live webcam capture, 5 one-click sample leaves, batch multi-leaf scouting (up to 20 images), and persistent JSON scan history with export.

---

## Project Structure

```text
plant-disease-classifier/
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── run.py                             # One-command launcher (opens browser after server binds)
├── backend/
│   ├── __init__.py
│   ├── app.py                         # Tornado async REST API & static file server
│   ├── model.py                       # PyTorch PlantDiseaseNet CNN + inference wrapper
│   ├── pathology_features.py          # Leaf segmentation, 12 pathology features & overlay PNG
│   ├── disease_knowledge.py           # Agriculture, Crop Health & PlantVillage agronomic database
│   ├── voice_localization.py          # Kannada, Hindi & English farmer advisories
│   ├── voice_engine.py                # Local native MP3 + optional neural / SAPI WAV synthesis
│   ├── build_voice_assets.py          # Script to generate 15 native MP3 clips (kn, hi, en)
│   ├── train.py                       # Training pipeline (synthetic & real PlantVillage --data-dir)
│   ├── test_system.py                 # Automated unittest suite
│   ├── data/
│   │   ├── samples/                   # 5 test leaf images (one per class)
│   │   └── audio/{kn,hi,en}/          # 15 pre-built native MP3 voice files
│   ├── models/
│   │   ├── plant_disease_net.pth      # Trained PyTorch model checkpoint
│   │   └── model_metadata.json        # Validation accuracy & per-class metrics
│   └── storage/
│       └── history.json               # Local scan history
└── frontend/
    ├── index.html                     # Web UI
    ├── css/styles.css                 # Responsive precision-agriculture styling
    └── js/app.js                      # Upload, camera, batch scan, audio player & history logic
```

---

## Setup & Run Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Rebuild Model or Native Audio Assets
```bash
python -m backend.train --samples-per-class 240 --epochs 14
python -m backend.build_voice_assets
```

To train on the official **PlantVillage** dataset (folder-per-class structure like `Tomato___healthy`, `Tomato___Early_blight`, `Tomato___Late_blight`, `Tomato___Leaf_Mold`, `Tomato___Bacterial_spot`, `Potato___Early_blight`, `Potato___Late_blight`, `Pepper,_bell___Bacterial_spot`):
```bash
python -m backend.train --data-dir /path/to/PlantVillage --epochs 20
```

### 3. Run the Website
```bash
python run.py --open-browser
```
- **On this PC**: open **http://127.0.0.1:8000**
- **On phones on the same Wi-Fi**: open the `Phone / LAN URL` printed in the terminal (e.g. `http://192.168.x.x:8000`). If Windows Firewall blocks incoming phone connections, allow Python / TCP port `8000` on Private networks.
- **On any phone anywhere (mobile data / outside Wi-Fi)**: expose the running app with a public HTTPS tunnel (`cloudflared tunnel --url http://127.0.0.1:8000` or `ngrok http 8000`), or deploy using the included `Procfile`.

### 4. Run Automated Tests
```bash
python -m unittest backend.test_system -v
```

---

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service status, PyTorch device, validation accuracy |
| `GET` | `/api/overview` | Agriculture, Crop Health & PlantVillage pillars + 5-class catalog |
| `GET` | `/api/samples` | List of 5 built-in sample leaf images |
| `POST` | `/api/predict` | Classify single image (`multipart/form-data` `file`, JSON `image_base64`, or `sample_id`) |
| `POST` | `/api/predict-batch` | Classify up to 20 uploaded leaf images (`files`) |
| `GET` | `/api/voice-capabilities` | Supported languages, pre-built MP3 count, local SAPI voices |
| `POST` | `/api/speak` | Return native Kannada (`kn`), Hindi (`hi`), or English (`en`) audio |
| `GET` | `/api/history` | Retrieve recent scan history |
| `DELETE` | `/api/history` | Clear saved scan history |
