"""
phone_watcher.py
────────────────────────────────────────────────────────────────
Watches the webcam. If anyone in frame is detected using a phone,
a floating VLC window plays the video on repeat WITH SOUND.
The moment phone use stops, the video is immediately closed.

Dependencies:
    pip install opencv-python ultralytics

VLC must be installed (https://www.videolan.org/vlc/) but python-vlc is
NOT needed — VLC is launched as a subprocess, avoiding all DLL/arch issues.

YOLO model used: yolov8n.pt  (auto-downloaded on first run)
"""

import sys
import os
import subprocess
import threading
import winreg
import time
import ctypes

import cv2
from ultralytics import YOLO

# ──────────────────────────────────────────────────────────────
# ★  CONFIGURE THIS  ★
VIDEO_PATH = r"C:\Users\Sparsh S Bhore\Downloads\skeleton banging shield - robparx (1080p, h264, youtube).mp4"   # ← replace with your video path
# ──────────────────────────────────────────────────────────────

PHONE_CLASS_ID  = 67      # COCO class 67 = "cell phone"
DETECTION_CONF  = 0.45    # confidence threshold
CAMERA_INDEX    = 0       # 0 = default webcam
WINDOW_NAME     = "Phone Watcher - Active"

DETECT_WIDTH    = 640     # downscale for faster YOLO inference
DETECT_HEIGHT   = 360

PLAYER_W        = 960     # floating VLC window size
PLAYER_H        = 540


# ── Locate VLC executable ──────────────────────────────────────

def find_vlc_exe() -> str:
    """Return path to vlc.exe, searching registry then common locations."""
    keys = [
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\VideoLAN\VLC"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\VideoLAN\VLC"),
        (winreg.HKEY_CURRENT_USER,  r"SOFTWARE\VideoLAN\VLC"),
    ]
    for hive, key_path in keys:
        try:
            with winreg.OpenKey(hive, key_path) as k:
                install_dir, _ = winreg.QueryValueEx(k, "InstallDir")
                exe = os.path.join(install_dir, "vlc.exe")
                if os.path.isfile(exe):
                    return exe
        except FileNotFoundError:
            continue

    fallbacks = [
        r"C:\Program Files\VideoLAN\VLC\vlc.exe",
        r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe",
    ]
    for exe in fallbacks:
        if os.path.isfile(exe):
            return exe

    return ""



def bring_to_front(title_fragment: str):
    """Raise the first window whose title contains title_fragment."""
    try:
        user32 = ctypes.windll.user32
        user32.AllowSetForegroundWindow(-1)
        hwnd = _find_hwnd(title_fragment)
        if hwnd:
            user32.ShowWindow(hwnd, 9)          # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
    except Exception as e:
        print(f"[WARN] bring_to_front: {e}")


def _find_hwnd(fragment: str):
    user32 = ctypes.windll.user32
    result = ctypes.c_void_p(None)

    def cb(hwnd, _):
        n = user32.GetWindowTextLengthW(hwnd)
        if n:
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if fragment.lower() in buf.value.lower():
                result.value = hwnd
                return False
        return True

    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    user32.EnumWindows(WNDENUMPROC(cb), 0)
    return result.value


def resize_window(title_fragment: str, w: int, h: int, timeout: float = 4.0):

    user32   = ctypes.windll.user32
    deadline = time.time() + timeout
    hwnd     = None
    while hwnd is None and time.time() < deadline:
        hwnd = _find_hwnd(title_fragment)
        if hwnd is None:
            time.sleep(0.1)
    if hwnd:
        SWP_NOMOVE   = 0x0002
        SWP_NOZORDER = 0x0004
        user32.SetWindowPos(hwnd, None, 0, 0, w, h, SWP_NOMOVE | SWP_NOZORDER)


# ── VLC subprocess player ──────────────────────────────────────

class VideoPlayer:
    def __init__(self, vlc_exe: str, video_path: str, w: int, h: int):
        self.vlc_exe    = vlc_exe
        self.video_path = video_path
        self.w          = w
        self.h          = h
        self._proc      = None
        self._lock      = threading.Lock()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def start(self):
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return   # already playing

            cmd = [
                self.vlc_exe,
                self.video_path,
                "--loop",
                "--no-video-title-show",
                "--width",  str(self.w),
                "--height", str(self.h),
                "--no-qt-fs-controller",
                "--qt-minimal-view",
                "--no-osd",
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        # Resize the window once VLC creates it
        threading.Thread(
            target=resize_window,
            args=("VLC", self.w, self.h),
            daemon=True,
        ).start()

    def stop(self):
        with self._lock:
            if self._proc is None:
                return
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


# ── Threaded YOLO detector ─────────────────────────────────────

class PhoneDetector:

    def __init__(self, model: YOLO, conf: float, class_id: int):
        self.model          = model
        self.conf           = conf
        self.class_id       = class_id
        self.phone_detected = False

        self._frame      = None
        self._frame_lock = threading.Lock()
        self._new_frame  = threading.Event()
        self._stop       = threading.Event()
        self._thread     = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, frame):
        with self._frame_lock:
            self._frame = frame
        self._new_frame.set()

    def _run(self):
        while not self._stop.is_set():
            if not self._new_frame.wait(timeout=0.5):
                continue
            self._new_frame.clear()
            with self._frame_lock:
                frame = self._frame
            if frame is None:
                continue
            results  = self.model(frame, verbose=False, conf=self.conf)
            detected = False
            for r in results:
                for cls_id in r.boxes.cls.tolist():
                    if int(cls_id) == self.class_id:
                        detected = True
                        break
                if detected:
                    break
            self.phone_detected = detected

    def shutdown(self):
        self._stop.set()
        self._new_frame.set()
        self._thread.join(timeout=2.0)


# ── Main ──────────────────────────────────────────────────────

def main():
    # Validate paths
    if not os.path.isfile(VIDEO_PATH):
        sys.exit(f"[ERROR] Video not found: {VIDEO_PATH}\n"
                 "Edit VIDEO_PATH at the top of this script.")

    vlc_exe = find_vlc_exe()
    if not vlc_exe:
        sys.exit("[ERROR] vlc.exe not found. Install VLC from https://www.videolan.org/vlc/")

    print(f"[INFO] Using VLC: {vlc_exe}")
    print("[INFO] Loading YOLOv8 model …")
    model = YOLO("yolov8n.pt")

    # Open webcam (DirectShow = fastest on Windows)
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open webcam.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS,          60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    # Seed the camera window with a real frame (no phantom blank window)
    ok, seed = cap.read()
    if not ok:
        sys.exit("[ERROR] Could not read from webcam.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 960, 540)
    cv2.imshow(WINDOW_NAME, seed)
    cv2.waitKey(1)

    time.sleep(0.25)
    bring_to_front(WINDOW_NAME)

    detector    = PhoneDetector(model, DETECTION_CONF, PHONE_CLASS_ID)
    player      = VideoPlayer(vlc_exe, VIDEO_PATH, PLAYER_W, PLAYER_H)
    phone_prev  = False
    frame_count = 0

    print("[INFO] Watching … press  Q  or  ESC  in the camera window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            frame_count += 1


            if frame_count % 2 == 0:
                small = cv2.resize(frame, (DETECT_WIDTH, DETECT_HEIGHT))
                detector.submit(small)

            phone_now = detector.phone_detected

            if phone_now and not phone_prev:
                print("[EVENT] Phone detected  → playing video.")
                player.start()
            elif not phone_now and phone_prev:
                print("[EVENT] Phone gone      → stopping video.")
                player.stop()

            phone_prev = phone_now

            label = "PHONE DETECTED" if phone_now else "No phone"
            color = (0, 0, 220) if phone_now else (0, 200, 0)
            cv2.putText(frame, label, (18, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break

    finally:
        detector.shutdown()
        player.stop()
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Exited cleanly.")


if __name__ == "__main__":
    main()