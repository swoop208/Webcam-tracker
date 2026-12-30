# Webcam Tracker

A Python app that tracks faces, hands, motion, or a selected object in a live webcam feed.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python webcamtracker.py
python webcamtracker.py --camera 1   # use a different camera
```

The first time you press `h`, the hand model is downloaded (internet required).

## Controls

| Key | Action |
|-----|--------|
| `f` | Track faces (default) |
| `h` | Track hands with a skeleton overlay |
| `m` | Track motion |
| `o` | Select an object (drag a box, then press Enter or Space) |
| `t` | Clear the trail |
| `q` / `Esc` | Quit |

A trail follows the largest box.

## Tips

- Face detection works best when you look straight at the camera.
- Keep the camera still in motion mode.
- Use a virtual environment to avoid conflicts between OpenCV packages.
