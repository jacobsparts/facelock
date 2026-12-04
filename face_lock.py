import ctypes
from ctypes import wintypes
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import time

import cv2
from PIL import Image, ImageDraw
import pystray

TIMEOUT = 15
INPUT_IDLE_TIMEOUT = 15
LOOP_WAIT = 1.0
DIAGNOSTIC_SECONDS = 15
LOCK_SCORE = 0.85
DIAGNOSTIC_SCORE_FLOOR = 0.10
COLORS = {"Starting": "#2563eb", "On": "#15803d", "Paused": "#6b7280",
          "Camera unavailable": "#b45309"}
log = logging.getLogger("FaceLock")


def badge(status):
    image = Image.new("RGBA", (64, 64))
    draw = ImageDraw.Draw(image)
    draw.ellipse((1, 1, 62, 62), fill=COLORS[status])
    draw.arc((22, 14, 42, 38), 180, 360, fill="white", width=4)
    draw.rounded_rectangle((18, 29, 46, 49), radius=4, fill="white")
    return image


class LastInputInfo(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def input_idle_seconds():
    info = LastInputInfo()
    info.cbSize = ctypes.sizeof(info)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return None
    ticks = ctypes.windll.kernel32.GetTickCount()
    return ((ticks - info.dwTime) & 0xFFFFFFFF) / 1000


def should_lock(face_absent_seconds, idle_seconds):
    return (face_absent_seconds >= TIMEOUT and idle_seconds is not None
            and idle_seconds >= INPUT_IDLE_TIMEOUT)


def load_yunet():
    model = Path(__file__).with_name("face_detection_yunet_2023mar.onnx")
    detector = cv2.FaceDetectorYN.create(str(model), "", (640, 480), LOCK_SCORE)
    if detector is None:
        raise RuntimeError("Failed to load YuNet")
    return detector


def best_yunet_score(frame, detector):
    height, width = frame.shape[:2]
    if detector.getInputSize() != (width, height):
        detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None:
        return None
    return max((float(face[-1]) for face in faces if face[2] >= 30 and face[3] >= 30),
               default=None)


def diagnostic_score(frame, detector, accepted_score):
    if accepted_score is not None:
        return accepted_score
    detector.setScoreThreshold(DIAGNOSTIC_SCORE_FLOOR)
    try:
        return best_yunet_score(frame, detector)
    finally:
        detector.setScoreThreshold(LOCK_SCORE)


def show_detection_results(yunet, no_face, scores):
    total = yunet + no_face
    rows = [f"{index:2d}. {'none' if score is None else f'{score:.3f}'}"
            for index, score in enumerate(scores, 1)]
    message = (f"Frames checked: {total}\n\n"
               f"Face detected (YuNet): {yunet}\n"
               f"No face detected: {no_face}\n\n"
               f"Best score per frame (in order; normal cutoff {LOCK_SCORE:.2f}):\n"
               + "\n".join("    ".join(rows[i:i + 4]) for i in range(0, len(rows), 4))
               + f"\n\nNone = no candidate at {DIAGNOSTIC_SCORE_FLOOR:.2f} or higher"
                 " and at least 30 x 30 pixels.")
    if not ctypes.windll.user32.MessageBoxW(
            None, message, "FaceLock detection test results", 0x00010040):
        log.warning("Could not display detection test results")


def monitor(set_status, commands):
    cap = None
    active = True
    yunet = None
    last_face = time.monotonic()
    diagnostic_until = 0.0
    counts = None

    def end_diagnostic(reason):
        nonlocal counts
        if counts is not None:
            log.info("Detection diagnostic %s: yunet=%d no_face=%d",
                     reason, counts["yunet"], counts["no_face"])
            if reason == "completed":
                Thread(target=show_detection_results, kwargs=counts, daemon=True).start()
            counts = None

    try:
        while True:
            try:
                command = commands.get(timeout=LOOP_WAIT if active else None)
            except Empty:
                command = None

            if command == "stop":
                return
            if command == "diagnostic":
                if active and counts is None:
                    counts = dict(yunet=0, no_face=0, scores=[])
                    diagnostic_until = time.monotonic() + DIAGNOSTIC_SECONDS
                    log.info("Detection diagnostic started (%d seconds)", DIAGNOSTIC_SECONDS)
                continue
            if command == "pause":
                end_diagnostic("interrupted (paused)")
                active = False
                if cap is not None:
                    cap.release()
                    cap = None
                set_status("Paused")
            elif command == "resume" and not active:
                active = True
                set_status("Starting")
            if not active:
                continue

            try:
                if yunet is None:
                    yunet = load_yunet()
                if cap is None:
                    cap = cv2.VideoCapture(0)
                    last_face = time.monotonic()
                    first_frame = True
                ret, frame = cap.read()
                if not ret:
                    raise RuntimeError("Failed to read from webcam")
                score = best_yunet_score(frame, yunet)
                detection = "yunet" if score is not None else "no_face"
                if counts is not None and time.monotonic() < diagnostic_until:
                    counts["scores"].append(diagnostic_score(frame, yunet, score))
                    counts[detection] += 1
            except (cv2.error, RuntimeError):
                log.exception("Face detection stopped")
                yunet = None
                end_diagnostic("interrupted (detection error)")
                if cap is not None:
                    cap.release()
                    cap = None
                active = False
                set_status("Camera unavailable")
                continue

            if first_frame:
                set_status("On")
                first_frame = False
            now = time.monotonic()
            if counts is not None and now >= diagnostic_until:
                end_diagnostic("completed")
            if detection != "no_face":
                last_face = now
            elif now - last_face >= TIMEOUT and commands.empty():
                idle = input_idle_seconds()
                if should_lock(now - last_face, idle) and commands.empty():
                    if ctypes.windll.user32.LockWorkStation():
                        log.info("Walk-away lock requested")
                    else:
                        log.warning("Windows rejected walk-away lock request")
                    last_face = now
    finally:
        end_diagnostic("interrupted (stopped)")
        if cap is not None:
            cap.release()


def main():
    handler = RotatingFileHandler(Path(__file__).with_name("facelock.log"),
                                  maxBytes=65536, backupCount=1, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)

    commands = Queue()
    status = "Starting"

    def set_status(value):
        nonlocal status
        status = value
        icon.icon = badge(status)
        icon.title = f"FaceLock: {status}"
        icon.update_menu()
        log.info("%s", status)

    icon = pystray.Icon("FaceLock", badge(status), f"FaceLock: {status}",
        pystray.Menu(
            pystray.MenuItem(f"Run {DIAGNOSTIC_SECONDS}-second detection test", lambda: commands.put("diagnostic"),
                             enabled=lambda item: status == "On"),
            pystray.MenuItem("Pause FaceLock", lambda: commands.put("pause"),
                             enabled=lambda item: status in ("On", "Starting")),
            pystray.MenuItem("Resume FaceLock", lambda: commands.put("resume"),
                             enabled=lambda item: status in ("Paused", "Camera unavailable")),
        ))
    worker = Thread(target=monitor, args=(set_status, commands), daemon=True)

    def setup(tray):
        tray.visible = True
        worker.start()

    try:
        icon.run(setup=setup)
    finally:
        commands.put("stop")
        if worker.ident is not None:
            worker.join(timeout=3)


if __name__ == "__main__":
    main()
