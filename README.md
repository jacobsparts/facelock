# FaceLock

Windows walk-away lock based on [tue-broadcast/FaceLock](https://github.com/tue-broadcast/FaceLock). It analyzes webcam frames locally using OpenCV YuNet, without saving or uploading frames. It detects any face, not a specific person, and never unlocks Windows. Keep the normal Windows idle lock enabled as a fallback.

## Install and test

In Windows PowerShell, with Python 3.13 installed, run these commands from the repository directory:

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe .\face_lock.py
```

Use the FaceLock tray menu to pause or resume monitoring or to run a 15-second diagnostic. The diagnostic popup shows per-frame scores. FaceLock checks roughly once a second and requests a lock when it has seen neither a qualifying face nor keyboard or mouse input for at least 15 seconds. The YuNet cutoff is 0.85; detections must be at least 30 × 30 pixels.

To start at sign-in, create a Task Scheduler task that runs only when your user is logged on. Trigger it at your logon, set the program to the absolute path to `.venv\Scripts\pythonw.exe`, set the argument to `face_lock.py`, and set **Start in** to the repository directory. Disable the task's execution time limit so it can keep monitoring.

The upstream utility and [YuNet model](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) are MIT-licensed; see `LICENSE` and `LICENSE-YuNet`.
