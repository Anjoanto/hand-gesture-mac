# Hand control

Move the pointer, click, drag, and scroll by showing one hand to the Mac’s camera.

The preview is mirrored, so your hand and the pointer move the same way. Two boxes are drawn on it. Keep your hand inside the gray one so the tracker can see it clearly. The yellow box is the live area: that patch of the frame maps onto the whole screen, so your hand can stay near the center.

## Setup

macOS, Python 3.9 or newer. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python hand_control.py
```

The first launch can sit there for a minute with no window. MediaPipe pulls in Matplotlib, and Matplotlib builds a font cache once. Later launches open quickly.

The first launch also asks for the camera. Allow it.

The pointer will not move until the same app is allowed to control the computer:

1. Open **System Settings → Privacy & Security → Accessibility**.
2. Turn on the app that launched Python. That is Terminal, iTerm, or Cursor, whichever one you started the script from.
3. If the pointer still stays put, quit and run the script again after granting access.

Camera access is the matching switch under **Privacy & Security → Camera**.

## Gestures

| Gesture | Action |
| --- | --- |
| Index finger up, move it | Moves the pointer |
| Quick pinch, thumb + index | Left click |
| Pinch thumb + index and hold, or pinch and move | Drag. Let go to drop |
| Pinch thumb + middle, then let go | Right click |
| Index and middle up, ring and pinky folded, move up or down | Scroll |
| Closed fist, held briefly | Pause or resume |

The preview shows the current gesture. `L` and `R` are the live thumb-to-index and thumb-to-middle distances, as a fraction of the hand size. A pinch registers when that number drops below `PINCH_RATIO`.

While the preview window is focused, **Q** quits and **Space** pauses. **Ctrl+C** in the terminal quits even if the preview is not focused. Pause with a fist before grabbing the mouse, so the pointer stops following your hand.

## Tuning

Everything you are likely to change sits at the top of `hand_control.py`.

| Setting | Effect |
| --- | --- |
| `SENSITIVITY` | Higher means less hand travel covers the screen |
| `SMOOTHING` | Lower is steadier while your hand is still. A quick move still follows |
| `MODEL_COMPLEXITY` | `1` tracks more accurately. Set it to `0` if the fps number on the preview drops into the teens |
| `PINCH_RATIO` | Higher fires a pinch from farther apart. Lower demands a tighter pinch |
| `DRAG_HOLD` | How long a still pinch must last before it becomes a drag |
| `DRAG_SLOP` | How far a pinch can move, in points, before it becomes a drag |
| `CLICK_COOLDOWN` | Minimum time between clicks |
| `SCROLL_SENSITIVITY` | How fast the page moves |
| `SCROLL_DIRECTION` | Set to `-1` if up and down feel reversed |
| `ZONE_WIDTH`, `ZONE_HEIGHT`, `ZONE_CENTER_X`, `ZONE_CENTER_Y` | Shape and place of the live area |
| `MODEL_COMPLEXITY` | `0` is lighter. `1` tracks a little more steadily |
| `MIRROR` | Turn off if you want the raw camera view |

## Accuracy

The preview prints `L`, `R`, the index-finger angle, and fps. `L` and `R` are the live pinch distances. A straight index finger reads near 170 degrees, and a curled one falls under 110.

If the pointer still jitters, lower `SMOOTHING`. If pinches do not register, raise `PINCH_RATIO` until `L` drops under it when you pinch. Face a light, and keep the whole hand inside the gray box.

## Notes

Mouse events go through Quartz, not pyautogui. A drag has to be a left-button-dragged event; pyautogui’s move only sends a plain mouse-moved event, so a held pinch would not actually drag windows.

MediaPipe is pinned to 0.10.9. That release still includes the Hands solution (`mp.solutions.hands`) and still publishes an Intel macOS wheel. Later MediaPipe builds removed that API, and current wheels are Apple silicon only.
