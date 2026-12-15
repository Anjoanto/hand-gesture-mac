#!/usr/bin/env python3
"""Control the Mac pointer with hand gestures from the built-in webcam.

Quit with Q while the preview window is focused, or Ctrl+C in the terminal.
A closed fist pauses tracking so you can take the pointer back.
"""

from __future__ import annotations

import math
import os
import sys
import time
from typing import Optional

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import Quartz


# ---------------------------------------------------------------------------
# Settings. Tweak these; nothing below this block needs editing for feel.
# ---------------------------------------------------------------------------

CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
# 0 is faster, 1 is steadier. Use 0 on an Intel Mac.
MODEL_COMPLEXITY = 0
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.5

# Mirror the preview so moving your hand right moves the pointer right.
MIRROR = True

# Higher sensitivity: a smaller hand motion covers the whole screen.
SENSITIVITY = 1.35
# Share of the camera frame that maps onto the full display at sensitivity 1.
ZONE_WIDTH = 0.50
ZONE_HEIGHT = 0.55
# Normalized center of that zone. Lower ZONE_CENTER_Y if your hand sits low.
ZONE_CENTER_X = 0.50
ZONE_CENTER_Y = 0.48

# How much of each new position to keep. Lower is smoother, higher is snappier.
SMOOTHING = 0.32
# Cap on pointer travel per frame, in points, so a bad detect cannot teleport.
MAX_STEP = 90

# Pinch when thumb-to-fingertip distance / hand size is below this.
# Raise it if pinches never register. Lower it if they fire too easily.
PINCH_RATIO = 0.42
# Once pinched, the fingers must open past PINCH_RATIO * this to release.
PINCH_RELEASE_FACTOR = 1.28

# A pinch shorter than this, that also stays inside DRAG_SLOP, is a left click.
# A longer pinch, or one that moves farther than DRAG_SLOP, drags until release.
DRAG_HOLD = 0.20
DRAG_SLOP = 40
# Minimum gap between left and right clicks.
CLICK_COOLDOWN = 0.32

# Finger reach (tip-to-wrist / palm size). Extended fingers are longer than
# curled ones. The gap between the two numbers stops the pose flickering.
EXTENDED_RATIO = 1.60
CURLED_RATIO = 1.28
# All four fingertips inside this reach counts as a fist.
FIST_RATIO = 1.38
# Fist must be held this long before pause toggles, so a wave does not pause.
FIST_HOLD = 0.28

# Scroll gain. Higher moves the page faster. Set the direction to -1 if
# up and down feel backwards.
SCROLL_SENSITIVITY = 42
SCROLL_DIRECTION = 1
SCROLL_DEADZONE = 0.004

# How long a one-shot gesture name stays on screen.
FLASH_SEC = 0.45

WINDOW_NAME = "Hand Control"


# MediaPipe hand topology.
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def dist(lm, a: int, b: int) -> float:
    return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y)


def hand_scale(lm) -> float:
    return max(dist(lm, WRIST, MIDDLE_MCP), 1e-4)


def tip_reach(lm, tip: int) -> float:
    return dist(lm, WRIST, tip) / hand_scale(lm)


def pinch_ratio(lm, tip: int) -> float:
    return dist(lm, THUMB_TIP, tip) / hand_scale(lm)


def zone_halves() -> tuple[float, float]:
    sens = min(3.0, max(0.4, SENSITIVITY))
    half_w = min(0.49, (ZONE_WIDTH / sens) / 2)
    half_h = min(0.49, (ZONE_HEIGHT / sens) / 2)
    return half_w, half_h


def camera_to_screen(nx: float, ny: float, origin, size) -> tuple[float, float]:
    half_w, half_h = zone_halves()
    tx = (nx - (ZONE_CENTER_X - half_w)) / (2 * half_w)
    ty = (ny - (ZONE_CENTER_Y - half_h)) / (2 * half_h)
    tx = min(1.0, max(0.0, tx))
    ty = min(1.0, max(0.0, ty))
    ox, oy = origin
    w, h = size
    return ox + tx * w, oy + ty * h


def zone_pixels(width: int, height: int) -> tuple[int, int, int, int]:
    half_w, half_h = zone_halves()
    x0 = int((ZONE_CENTER_X - half_w) * width)
    y0 = int((ZONE_CENTER_Y - half_h) * height)
    x1 = int((ZONE_CENTER_X + half_w) * width)
    y1 = int((ZONE_CENTER_Y + half_h) * height)
    return (
        max(0, x0),
        max(0, y0),
        min(width - 1, x1),
        min(height - 1, y1),
    )


class Smoother:
    def __init__(self) -> None:
        self.x: Optional[float] = None
        self.y: Optional[float] = None

    def reset(self) -> None:
        self.x = None
        self.y = None

    def push(self, x: float, y: float) -> tuple[float, float]:
        alpha = min(1.0, max(0.05, SMOOTHING))
        if self.x is None or self.y is None:
            self.x, self.y = x, y
            return x, y
        nx = alpha * x + (1.0 - alpha) * self.x
        ny = alpha * y + (1.0 - alpha) * self.y
        step = math.hypot(nx - self.x, ny - self.y)
        if step > MAX_STEP > 0:
            scale = MAX_STEP / step
            nx = self.x + (nx - self.x) * scale
            ny = self.y + (ny - self.y) * scale
        self.x, self.y = nx, ny
        return nx, ny


class Mouse:
    """Posts real Quartz mouse events, including drag, which pyautogui does not."""

    def __init__(self) -> None:
        bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        try:
            self.origin = (float(bounds.origin.x), float(bounds.origin.y))
            self.size = (float(bounds.size.width), float(bounds.size.height))
        except AttributeError:
            (x, y), (w, h) = bounds
            self.origin = (float(x), float(y))
            self.size = (float(w), float(h))
        self.pos = (
            self.origin[0] + self.size[0] / 2,
            self.origin[1] + self.size[1] / 2,
        )
        self.down = False

    def _clamp(self, x: float, y: float) -> tuple[float, float]:
        ox, oy = self.origin
        w, h = self.size
        return (
            min(ox + w - 1, max(ox, x)),
            min(oy + h - 1, max(oy, y)),
        )

    def _post(self, kind, x: float, y: float, button) -> None:
        event = Quartz.CGEventCreateMouseEvent(None, kind, (x, y), button)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    def move(self, x: float, y: float, dragging: bool = False) -> None:
        x, y = self._clamp(x, y)
        self.pos = (x, y)
        kind = (
            Quartz.kCGEventLeftMouseDragged
            if dragging and self.down
            else Quartz.kCGEventMouseMoved
        )
        self._post(kind, x, y, Quartz.kCGMouseButtonLeft)

    def left_down(self, x: float, y: float) -> None:
        x, y = self._clamp(x, y)
        self.pos = (x, y)
        self._post(Quartz.kCGEventLeftMouseDown, x, y, Quartz.kCGMouseButtonLeft)
        self.down = True

    def left_up(self, x: Optional[float] = None, y: Optional[float] = None) -> None:
        if x is None or y is None:
            x, y = self.pos
        x, y = self._clamp(x, y)
        self.pos = (x, y)
        self._post(Quartz.kCGEventLeftMouseUp, x, y, Quartz.kCGMouseButtonLeft)
        self.down = False

    def left_click(self, x: float, y: float) -> None:
        self.left_down(x, y)
        time.sleep(0.015)
        self.left_up(x, y)

    def right_click(self, x: float, y: float) -> None:
        x, y = self._clamp(x, y)
        self.pos = (x, y)
        self._post(Quartz.kCGEventRightMouseDown, x, y, Quartz.kCGMouseButtonRight)
        time.sleep(0.015)
        self._post(Quartz.kCGEventRightMouseUp, x, y, Quartz.kCGMouseButtonRight)

    def scroll(self, lines: int) -> None:
        if not lines:
            return
        event = Quartz.CGEventCreateScrollWheelEvent(
            None,
            Quartz.kCGScrollEventUnitLine,
            1,
            int(lines),
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    def release(self) -> None:
        if self.down:
            self.left_up()


class PinchTrack:
    def __init__(self) -> None:
        self.active = False
        self.dragged = False
        self.t0 = 0.0
        self.x = 0.0
        self.y = 0.0

    def clear(self) -> None:
        self.active = False
        self.dragged = False


class GestureController:
    def __init__(self, mouse: Mouse) -> None:
        self.mouse = mouse
        self.smoother = Smoother()
        self.tracking = False
        self.paused = False
        self.pinch = PinchTrack()
        self.pinch_on = {"index": False, "middle": False}
        self.last_click = 0.0
        self.fist_since: Optional[float] = None
        self.fist_latched = False
        self.scroll_y: Optional[float] = None
        self.scroll_accum = 0.0
        self.flash_label = ""
        self.flash_until = 0.0
        self.debug = ""
        self._middle_fall = False

    def toggle_pause(self) -> None:
        self._cancel_pointer()
        self.paused = not self.paused

    def lost(self) -> str:
        self._end_index_pinch(time.monotonic(), click=False)
        self.pinch_on = {"index": False, "middle": False}
        self.fist_since = None
        self.fist_latched = False
        self.scroll_y = None
        self.scroll_accum = 0.0
        self.tracking = False
        self.smoother.reset()
        self.debug = ""
        return "paused" if self.paused else "no hand"

    def update(self, lm, now: float) -> str:
        self._middle_fall = False
        self.debug = "L {:.2f}   R {:.2f}".format(
            pinch_ratio(lm, INDEX_TIP),
            pinch_ratio(lm, MIDDLE_TIP),
        )
        if self._handle_fist(lm, now):
            return self._display("paused" if self.paused else "fist", now)
        if self.paused:
            return self._display("paused", now)

        index_on = self._pinch_held("index", pinch_ratio(lm, INDEX_TIP))
        middle_on = self._pinch_held("middle", pinch_ratio(lm, MIDDLE_TIP))
        # Index wins when both fingertips are inside the pinch threshold.
        if index_on:
            self.scroll_y = None
            anchor = (
                (lm[THUMB_TIP].x + lm[INDEX_TIP].x) / 2,
                (lm[THUMB_TIP].y + lm[INDEX_TIP].y) / 2,
            )
            x, y = self._track(anchor)
            self._index_pinch(now, x, y)
            label = "drag" if self.pinch.dragged else "pinch"
            return self._display(label, now)

        self._end_index_pinch(now, click=True)

        if middle_on:
            self.scroll_y = None
            self._track((lm[MIDDLE_TIP].x, lm[MIDDLE_TIP].y))
            return self._display("middle pinch", now)

        if self._middle_fall and now - self.last_click >= CLICK_COOLDOWN:
            self.mouse.right_click(*self.mouse.pos)
            self.last_click = now
            self._flash("right click", now)
            return self._display("right click", now)

        if self._scroll_pose(lm):
            if self.tracking:
                self.tracking = False
                self.smoother.reset()
            self._scroll(lm)
            return self._display("scroll", now)

        self.scroll_y = None
        self.scroll_accum = 0.0
        if tip_reach(lm, INDEX_TIP) >= EXTENDED_RATIO:
            self._track((lm[INDEX_TIP].x, lm[INDEX_TIP].y))
            return self._display("move", now)

        self.tracking = False
        return self._display("ready", now)

    def _pinch_held(self, name: str, ratio: float) -> bool:
        was = self.pinch_on[name]
        limit = PINCH_RATIO * (PINCH_RELEASE_FACTOR if was else 1.0)
        now_on = ratio < limit
        self.pinch_on[name] = now_on
        if name == "middle":
            self._middle_fall = was and not now_on
        return now_on

    def _handle_fist(self, lm, now: float) -> bool:
        reaches = [tip_reach(lm, tip) for tip in (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)]
        fist = all(reach < FIST_RATIO for reach in reaches)
        if not fist:
            self.fist_since = None
            self.fist_latched = False
            return False
        # Let go of the button as soon as the hand closes, before the hold
        # timer toggles pause. Otherwise a drag stays stuck while the fist forms.
        self._cancel_pointer()
        if self.fist_since is None:
            self.fist_since = now
        elif not self.fist_latched and now - self.fist_since >= FIST_HOLD:
            self.paused = not self.paused
            self.fist_latched = True
            self._cancel_pointer()
        return True

    def _index_pinch(self, now: float, x: float, y: float) -> None:
        if not self.pinch.active:
            self.pinch.active = True
            self.pinch.dragged = False
            self.pinch.t0 = now
            self.pinch.x = x
            self.pinch.y = y
            return
        if self.pinch.dragged:
            return
        moved = math.hypot(x - self.pinch.x, y - self.pinch.y)
        if now - self.pinch.t0 >= DRAG_HOLD or moved >= DRAG_SLOP:
            self.mouse.left_down(x, y)
            self.pinch.dragged = True
            self.mouse.move(x, y, dragging=True)

    def _end_index_pinch(self, now: float, click: bool) -> None:
        if not self.pinch.active:
            return
        dragged = self.pinch.dragged
        x, y = self.mouse.pos
        self.pinch.clear()
        if dragged:
            self.mouse.left_up(x, y)
            self._flash("drop", now)
            return
        if click and now - self.last_click >= CLICK_COOLDOWN:
            self.mouse.left_click(x, y)
            self.last_click = now
            self._flash("left click", now)

    def _cancel_pointer(self) -> None:
        self._end_index_pinch(time.monotonic(), click=False)
        self.pinch_on = {"index": False, "middle": False}
        self.scroll_y = None
        self.scroll_accum = 0.0
        self.tracking = False
        self.smoother.reset()

    def _scroll_pose(self, lm) -> bool:
        index_up = tip_reach(lm, INDEX_TIP) >= EXTENDED_RATIO
        middle_up = tip_reach(lm, MIDDLE_TIP) >= EXTENDED_RATIO
        ring_down = tip_reach(lm, RING_TIP) <= CURLED_RATIO
        pinky_down = tip_reach(lm, PINKY_TIP) <= CURLED_RATIO
        return index_up and middle_up and ring_down and pinky_down

    def _scroll(self, lm) -> None:
        y = (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y) / 2
        if self.scroll_y is None:
            self.scroll_y = y
            return
        delta = self.scroll_y - y
        self.scroll_y = y
        if abs(delta) < SCROLL_DEADZONE:
            return
        self.scroll_accum += delta * SCROLL_SENSITIVITY * SCROLL_DIRECTION
        ticks = int(self.scroll_accum)
        if ticks:
            self.scroll_accum -= ticks
            self.mouse.scroll(ticks)

    def _track(self, point: tuple[float, float]) -> tuple[float, float]:
        raw_x, raw_y = camera_to_screen(point[0], point[1], self.mouse.origin, self.mouse.size)
        if not self.tracking:
            self.smoother.reset()
            self.tracking = True
        x, y = self.smoother.push(raw_x, raw_y)
        self.mouse.move(x, y, dragging=self.pinch.dragged)
        return x, y

    def _flash(self, label: str, now: float) -> None:
        self.flash_label = label
        self.flash_until = now + FLASH_SEC

    def _display(self, label: str, now: float) -> str:
        if now < self.flash_until:
            return self.flash_label
        return label


def open_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(
            "Could not open the camera. Close other apps using it, and allow "
            "camera access for the app that launched Python (Terminal or Cursor) "
            "in System Settings → Privacy & Security → Camera."
        )
    return cap


def draw_overlay(frame, proto, label: str, debug: str) -> None:
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = zone_pixels(width, height)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (180, 200, 40), 1)

    if proto is not None:
        mp_drawing.draw_landmarks(
            frame,
            proto,
            mp_hands.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style(),
        )

    colors = {
        "move": (80, 200, 90),
        "drag": (40, 160, 255),
        "pinch": (40, 200, 255),
        "middle pinch": (40, 200, 255),
        "scroll": (220, 200, 40),
        "left click": (40, 220, 255),
        "right click": (40, 220, 255),
        "drop": (40, 160, 255),
        "paused": (60, 60, 230),
        "fist": (60, 60, 230),
        "no hand": (210, 210, 210),
        "ready": (210, 210, 210),
    }
    color = colors.get(label, (230, 230, 230))
    cv2.rectangle(frame, (0, 0), (width, 64), (18, 18, 18), -1)
    cv2.putText(
        frame,
        label,
        (16, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        color,
        2,
        cv2.LINE_AA,
    )
    footer = debug or "point with your index finger"
    cv2.rectangle(frame, (0, height - 58), (width, height), (18, 18, 18), -1)
    cv2.putText(
        frame,
        footer,
        (16, height - 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Q quit    Space pause    fist pauses",
        (16, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (170, 170, 170),
        1,
        cv2.LINE_AA,
    )


def main() -> None:
    print("Hand control")
    print("  Preview window: Q quits, Space pauses")
    print("  This terminal: Ctrl+C quits")
    print("  A closed fist pauses and resumes tracking")
    print("If the pointer never moves, enable Accessibility for this app in")
    print("System Settings → Privacy & Security → Accessibility.")
    print()

    mouse = Mouse()
    controller = GestureController(mouse)
    cap = open_camera()
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    failures = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > 30:
                    print("The camera stopped producing frames.")
                    break
                continue
            failures = 0
            if MIRROR:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)

            now = time.monotonic()
            proto = None
            if results.multi_hand_landmarks:
                proto = results.multi_hand_landmarks[0]
                label = controller.update(proto.landmark, now)
            else:
                label = controller.lost()

            draw_overlay(frame, proto, label, controller.debug)
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" "):
                controller.toggle_pause()
    except KeyboardInterrupt:
        pass
    finally:
        mouse.release()
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
