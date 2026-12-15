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
# 1 is the full landmark model and tracks much more steadily.
# Set this back to 0 if the preview becomes too choppy to use.
MODEL_COMPLEXITY = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.65
# Center portion of the frame that is actually scanned. Dropping the
# empty borders makes a small hand fill the model, which is the main
# accuracy gain. Keep the hand inside the box drawn on the preview.
DETECT_WIDTH = 0.84
DETECT_HEIGHT = 0.90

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

# Pointer feel. Lower is steadier while the hand is still, higher follows faster.
# Motion uses an adaptive filter, so a quick move stays responsive either way.
SMOOTHING = 0.28
# Extra responsiveness while the hand is actually moving, in screen points.
POINTER_BETA = 0.012
# Ignore pointer motion smaller than this, so leftover jitter does not crawl.
POINTER_DEADZONE = 2.0
# Cap on pointer travel per frame, in points, so a bad detect cannot teleport.
MAX_STEP = 120
# Reject a landmark that jumps farther than this fraction of the frame,
# unless it keeps happening. Kills single-frame glitches.
OUTLIER_JUMP = 0.18

# Pinch when the 3D thumb-to-fingertip distance / hand size is below this.
# Raise it if pinches never register. Lower it if they fire too easily.
PINCH_RATIO = 0.45
# Once pinched, the fingers must open past PINCH_RATIO * this to release.
PINCH_RELEASE_FACTOR = 1.28
# A pinch must be seen this many frames in a row before it counts.
PINCH_ARM_FRAMES = 2

# A pinch shorter than this, that also stays inside DRAG_SLOP, is a left click.
# A longer pinch, or one that moves farther than DRAG_SLOP, drags until release.
DRAG_HOLD = 0.20
DRAG_SLOP = 40
# Minimum gap between left and right clicks.
CLICK_COOLDOWN = 0.32

# Finger pose from the joint angle, in degrees. A straight finger is near 180.
# The release values sit lower so a pose does not flicker at the boundary.
EXTENDED_ANGLE = 152
EXTENDED_ANGLE_RELEASE = 132
CURLED_ANGLE = 112
CURLED_ANGLE_RELEASE = 138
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
# mcp, pip, tip. The angle at pip tells a straight finger from a curled one.
FINGERS = {
    "index": (5, 6, 8),
    "middle": (9, 10, 12),
    "ring": (13, 14, 16),
    "pinky": (17, 18, 20),
}

mp_hands = mp.solutions.hands


class Pt:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = x
        self.y = y
        self.z = z


def dist3(lm, a: int, b: int) -> float:
    dx = lm[a].x - lm[b].x
    dy = lm[a].y - lm[b].y
    dz = lm[a].z - lm[b].z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def hand_scale(lm) -> float:
    return max(dist3(lm, WRIST, MIDDLE_MCP), 1e-4)


def pinch_ratio(lm, tip: int) -> float:
    return dist3(lm, THUMB_TIP, tip) / hand_scale(lm)


def joint_angle(lm, a: int, b: int, c: int) -> float:
    """Angle in degrees at joint b, using the 3D landmark positions."""
    ax = lm[a].x - lm[b].x
    ay = lm[a].y - lm[b].y
    az = lm[a].z - lm[b].z
    cx = lm[c].x - lm[b].x
    cy = lm[c].y - lm[b].y
    cz = lm[c].z - lm[b].z
    dot = ax * cx + ay * cy + az * cz
    mag_a = math.sqrt(ax * ax + ay * ay + az * az) or 1e-6
    mag_c = math.sqrt(cx * cx + cy * cy + cz * cz) or 1e-6
    cosine = max(-1.0, min(1.0, dot / (mag_a * mag_c)))
    return math.degrees(math.acos(cosine))


def pointer_cutoff() -> float:
    # SMOOTHING 0.28 is the baseline. Lower it and the still hand gets steadier.
    scale = min(2.5, max(0.25, SMOOTHING / 0.28))
    return 1.05 * scale


def _alpha(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-3))
    return 1.0 / (1.0 + tau / max(dt, 1e-4))


class OneEuro:
    """Speed-adaptive low pass. Still points get heavy smoothing, fast ones do not."""

    def __init__(self, min_cutoff: float, beta: float) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.x: Optional[float] = None
        self.dx = 0.0
        self.t: Optional[float] = None

    def reset(self) -> None:
        self.x = None
        self.dx = 0.0
        self.t = None

    def filter(self, value: float, now: float) -> float:
        if self.x is None or self.t is None:
            self.x = value
            self.dx = 0.0
            self.t = now
            return value
        dt = max(now - self.t, 1e-4)
        self.t = now
        raw_dx = (value - self.x) / dt
        self.dx = _alpha(dt, 1.0) * raw_dx + (1.0 - _alpha(dt, 1.0)) * self.dx
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        a = _alpha(dt, cutoff)
        self.x = a * value + (1.0 - a) * self.x
        return self.x


class OneEuro2D:
    def __init__(self, min_cutoff: float, beta: float) -> None:
        self.x = OneEuro(min_cutoff, beta)
        self.y = OneEuro(min_cutoff, beta)

    def reset(self) -> None:
        self.x.reset()
        self.y.reset()

    def push(self, x: float, y: float, now: float) -> tuple[float, float]:
        return self.x.filter(x, now), self.y.filter(y, now)


class LandmarkFilter:
    """Smooths the 21 landmarks and drops one-frame jumps."""

    def __init__(self) -> None:
        self.filters = [
            (OneEuro(2.4, 3.0), OneEuro(2.4, 3.0), OneEuro(2.4, 3.0))
            for _ in range(21)
        ]
        self.last: Optional[list] = None
        self.rejects = 0

    def reset(self) -> None:
        for fx, fy, fz in self.filters:
            fx.reset()
            fy.reset()
            fz.reset()
        self.last = None
        self.rejects = 0

    def push(self, pts, now: float):
        if self.last is not None:
            jump = math.hypot(
                pts[INDEX_TIP].x - self.last[INDEX_TIP].x,
                pts[INDEX_TIP].y - self.last[INDEX_TIP].y,
            )
            if jump > OUTLIER_JUMP and self.rejects < 2:
                self.rejects += 1
                return self.last
        self.rejects = 0
        smoothed = []
        for i, p in enumerate(pts):
            fx, fy, fz = self.filters[i]
            smoothed.append(Pt(fx.filter(p.x, now), fy.filter(p.y, now), fz.filter(p.z, now)))
        self.last = smoothed
        return smoothed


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


def detection_rect(width: int, height: int) -> tuple[int, int, int, int]:
    cw = min(width, max(2, int(width * DETECT_WIDTH)))
    ch = min(height, max(2, int(height * DETECT_HEIGHT)))
    return (width - cw) // 2, (height - ch) // 2, cw, ch


def remap_landmarks(raw, x0: int, y0: int, cw: int, ch: int, width: int, height: int):
    """Move crop-relative landmarks back into full-frame coordinates."""
    z_scale = cw / float(width)
    pts = []
    for p in raw:
        pts.append(Pt(
            (x0 + p.x * cw) / width,
            (y0 + p.y * ch) / height,
            p.z * z_scale,
        ))
    return pts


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
        if not (dragging and self.down):
            if math.hypot(x - self.pos[0], y - self.pos[1]) < POINTER_DEADZONE:
                return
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
        self.smoother = OneEuro2D(pointer_cutoff(), POINTER_BETA)
        self.tracking = False
        self.paused = False
        self.pinch = PinchTrack()
        self.pinch_on = {"index": False, "middle": False}
        self.pinch_arm = {"index": 0, "middle": 0}
        self.extended = {name: False for name in FINGERS}
        self.curled = {name: False for name in FINGERS}
        self.now = 0.0
        self._last_xy: Optional[tuple[float, float]] = None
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
        self.pinch_arm = {"index": 0, "middle": 0}
        self.extended = {name: False for name in FINGERS}
        self.curled = {name: False for name in FINGERS}
        self.fist_since = None
        self.fist_latched = False
        self.scroll_y = None
        self.scroll_accum = 0.0
        self.tracking = False
        self.smoother.reset()
        self._last_xy = None
        self.debug = ""
        return "paused" if self.paused else "no hand"

    def update(self, lm, now: float) -> str:
        self.now = now
        self._middle_fall = False
        fingers = self._update_fingers(lm)
        self.debug = "L {:.2f}   R {:.2f}   idx {:.0f} deg".format(
            pinch_ratio(lm, INDEX_TIP),
            pinch_ratio(lm, MIDDLE_TIP),
            fingers["index"][2],
        )
        if self._handle_fist(fingers, now):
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

        if self._scroll_pose(fingers):
            if self.tracking:
                self.tracking = False
                self.smoother.reset()
                self._last_xy = None
            self._scroll(lm)
            return self._display("scroll", now)

        self.scroll_y = None
        self.scroll_accum = 0.0
        if fingers["index"][0]:
            self._track((lm[INDEX_TIP].x, lm[INDEX_TIP].y))
            return self._display("move", now)

        self.tracking = False
        return self._display("ready", now)

    def _update_fingers(self, lm):
        flags = {}
        for name, (mcp, pip, tip) in FINGERS.items():
            angle = joint_angle(lm, mcp, pip, tip)
            if self.extended[name]:
                extended = angle >= EXTENDED_ANGLE_RELEASE
            else:
                extended = angle >= EXTENDED_ANGLE
            if self.curled[name]:
                curled = angle <= CURLED_ANGLE_RELEASE
            else:
                curled = angle <= CURLED_ANGLE
            if extended and curled:
                curled = False
            self.extended[name] = extended
            self.curled[name] = curled
            flags[name] = (extended, curled, angle)
        return flags

    def _pinch_held(self, name: str, ratio: float) -> bool:
        was = self.pinch_on[name]
        if ratio < PINCH_RATIO:
            self.pinch_arm[name] += 1
        else:
            self.pinch_arm[name] = 0
        if was:
            now_on = ratio < PINCH_RATIO * PINCH_RELEASE_FACTOR
        else:
            now_on = self.pinch_arm[name] >= PINCH_ARM_FRAMES
        self.pinch_on[name] = now_on
        if name == "middle":
            self._middle_fall = was and not now_on
        return now_on

    def _handle_fist(self, fingers, now: float) -> bool:
        fist = all(fingers[name][1] for name in FINGERS)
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
        self.pinch_arm = {"index": 0, "middle": 0}
        self.scroll_y = None
        self.scroll_accum = 0.0
        self.tracking = False
        self.smoother.reset()
        self._last_xy = None

    def _scroll_pose(self, fingers) -> bool:
        return (
            fingers["index"][0]
            and fingers["middle"][0]
            and fingers["ring"][1]
            and fingers["pinky"][1]
        )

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
            self._last_xy = None
            self.tracking = True
        x, y = self.smoother.push(raw_x, raw_y, self.now)
        if self._last_xy is not None and MAX_STEP > 0:
            dx = x - self._last_xy[0]
            dy = y - self._last_xy[1]
            step = math.hypot(dx, dy)
            if step > MAX_STEP:
                scale = MAX_STEP / step
                x = self._last_xy[0] + dx * scale
                y = self._last_xy[1] + dy * scale
                self.smoother.x.x = x
                self.smoother.y.x = y
        self._last_xy = (x, y)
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


def draw_hand(frame, pts) -> None:
    height, width = frame.shape[:2]

    def xy(index: int) -> tuple[int, int]:
        return int(pts[index].x * width), int(pts[index].y * height)

    for connection in mp_hands.HAND_CONNECTIONS:
        if isinstance(connection, tuple):
            start, end = connection
        else:
            start, end = connection.start, connection.end
        cv2.line(frame, xy(start), xy(end), (190, 210, 70), 2, cv2.LINE_AA)
    for index in range(len(pts)):
        color = (50, 220, 80) if index == INDEX_TIP else (235, 235, 235)
        radius = 5 if index == INDEX_TIP else 3
        cv2.circle(frame, xy(index), radius, color, -1, cv2.LINE_AA)


def draw_overlay(frame, pts, label: str, debug: str) -> None:
    height, width = frame.shape[:2]
    dx, dy, dw, dh = detection_rect(width, height)
    cv2.rectangle(frame, (dx, dy), (dx + dw, dy + dh), (120, 120, 120), 1)
    x0, y0, x1, y1 = zone_pixels(width, height)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (180, 200, 40), 1)

    if pts is not None:
        draw_hand(frame, pts)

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
    stabilizer = LandmarkFilter()
    cap = open_camera()
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    failures = 0
    fps = 0.0
    last_tick = time.monotonic()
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

            height, width = frame.shape[:2]
            x0, y0, cw, ch = detection_rect(width, height)
            crop = frame[y0:y0 + ch, x0:x0 + cw]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)

            now = time.monotonic()
            dt = now - last_tick
            last_tick = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            pts = None
            if results.multi_hand_landmarks:
                raw = remap_landmarks(
                    results.multi_hand_landmarks[0].landmark,
                    x0, y0, cw, ch, width, height,
                )
                pts = stabilizer.push(raw, now)
                label = controller.update(pts, now)
            else:
                stabilizer.reset()
                label = controller.lost()

            footer = controller.debug
            if footer:
                footer = "{}   {:.0f} fps".format(footer, fps)
            draw_overlay(frame, pts, label, footer)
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
