# Hand Racer

A driving game you steer with your hands. Hold them up in front of your webcam as if you were gripping a steering wheel, and drive.

![Hand Racer gameplay](screenshot.png)

There is no controller and nothing to wear. The game finds your hands with [MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) and draws the road with [Pygame](https://www.pygame.org/).

## Controls

| Gesture | Action | Keyboard |
|---|---|---|
| Turn both hands like a wheel | Steer | Left / Right |
| Both hands closed | Accelerate | Up |
| Both hands open | Brake | Down |
| One index finger up, other hand closed | Boost | Space |

Other keys: **C** recentres the wheel, **Esc** quits.

Close both hands to start. Reach checkpoints to win more time, avoid the traffic, and stay off the grass. The time bonus shrinks as you go.

## Installation

You need a webcam and Python 3.13. Pygame has no ready-made Windows package for Python 3.15 yet.

Download or clone this repository, open a terminal in its folder, and run the commands for your system.

**Windows (PowerShell)**

```powershell
py -3.13 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe hand_racer.py
```

**Linux**

```bash
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python hand_racer.py
```

The first start downloads the hand model (about 8 MB). After that, the game works offline.

### Options

| Option | What it does |
|---|---|
| `--keyboard` | Play without a camera |
| `--camera 1` | Use another camera (the default is 0) |

## How it works

1. **Detect:** MediaPipe finds 21 points on each hand in every camera frame. This runs in a separate thread, so slow tracking doesn't slow down the game.
2. **Steer:** the angle of the line between the two hands becomes the wheel angle. A small dead zone and a smoothing filter remove the jitter.
3. **Recognise gestures:** a finger counts as straight when its tip is clearly further from the wrist than its middle joint. The straight fingers tell a fist, an open hand and a pointing finger apart.
4. **Drive:** the game turns this into speed and position, including the pull to the outside in bends.

## Tuning

These values are at the top of `hand_racer.py`:

| Setting | Effect |
|---|---|
| `FULL_LOCK_DEG` | Lower means sharper steering |
| `DEAD_ZONE_DEG` | Higher ignores more small movements |
| `SMOOTHING` | Higher reacts faster but shakes more |

Tracking works best in good light with both hands fully in the picture.

## Privacy

The camera picture is processed on your computer. The game does not save or upload it.

## Author

Ehsan Koushan ([@ehsan77ku](https://github.com/ehsan77ku))
