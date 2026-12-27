# DeepGuard AI — AI, Deepfake & Real Media Detector

A focused, zero-upload media detection website built to analyze images and videos locally and return a direct 3-class verdict: **`REAL`**, **`DEEPFAKE`**, or **`AI-GENERATED`**.

## What It Analyzes (100% Local)
1. **Sharpness (Laplacian Variance)** — detects crisp detail vs. blur/soft-focus seams.
2. **8×8 JPEG Block Pattern** — detects strong compression or double-encoding grids.
3. **Error Level Analysis (ELA X-ray)** — highlights mismatched compression zones across a 4×4 grid with live Quality & Gain sliders and a draggable Split Compare view.
4. **High-Pass Sensor Noise & Flatness** — separates natural camera grain from over-smooth synthetic surfaces or uneven tile noise.
5. **Face-vs-Background Consistency** — compares sharpness and noise inside the detected face box against the rest of the frame.
6. **Color & Binary Header Metadata Scan** — detects camera EXIF blocks, editing software tags, AI-generator strings, and generator-style resolutions.

For **videos**, samples up to **12 evenly spaced frames**, classifies each frame individually, and aggregates an overall video verdict with trend chart, filmstrip, sortable table, and CSV export.

## How to Run
Open `index.html` directly in any modern browser, or run:
```powershell
cd "C:\Users\wshri\.gemini\antigravity\scratch\deepguard-ai"
python -m http.server 8765
```
Then visit `http://localhost:8765`.
