# Webcam Tracker

A Python app that tracks faces, motion, or a selected object in a live webcam feed using OpenCV.

## Features

- Face detection (default mode)
- Motion detection
- Tracking of an object you select
- A trail that follows the largest box

## Requirements

- Python 3
- A webcam

## Installation

```bash
pip install "opencv-contrib-python<5"
```

## Usage

```bash
python webcamtracker.py
```

To use a different camera:

```bash
python webcamtracker.py --camera 1
```

## Controls

| Key | Action |
|-----|--------|
| `f` | Track faces |
| `m` | Track motion |
| `o` | Select an object (drag a box, then press Enter or Space) |
| `t` | Clear the trail |
| `q` / `Esc` | Quit |
## Tips

- Face detection works best when you look straight at the camera.
- Keep the camera still in motion mode.
- If you have `opencv-python` installed, uninstall it or use a virtual environment to avoid conflicts.
