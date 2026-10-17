# Hand-Tracked Rock, Paper, Scissors

A two-player Rock, Paper, Scissors game controlled with hand gestures in front
of a webcam. The program uses MediaPipe's legacy Hands solution to track hand
landmarks and OpenCV to display the live camera feed, detected gestures, and
round results.

## Features

- Detects up to two hands in the camera image and assigns them to Player 1 and
  Player 2 by their horizontal position.
- Recognizes Rock, Paper, and Scissors from extended-finger landmarks.
- Smooths gesture recognition across recent video frames to reduce flicker.
- Starts a round after both players hold open hands ready, counts down, and
  displays the result.
- Uses a mirrored camera view and shows hand landmarks and each player's
  current gesture.

## Requirements

- Python 3.12
- A webcam
- The packages listed in [`requirements.txt`](./requirements.txt)

The pinned MediaPipe version provides the legacy `mp.solutions.hands` API used
by this project.

## Installation

From the project directory, create and activate a virtual environment, then
install the dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

With the virtual environment activated, start the game:

```powershell
python main.py
```

The application opens the default camera (device `0`). If the wrong camera is
selected, change the device index in `cv2.VideoCapture(0)` in `main.py`.
Allow camera access if your operating system prompts for permission.

## How to play

1. Make sure both players' hands are visible in the camera view.
2. Both players hold open hands until the countdown begins.
3. On the countdown, each player shows Rock (closed fist), Paper (open hand),
   or Scissors (index and middle fingers extended).
4. The game displays the round result. If a gesture cannot be recognized for
   either player, the round cannot be played.
5. Press **Esc** to close the game.

The program displays each player's current detected gesture; it does not keep a
running score.
