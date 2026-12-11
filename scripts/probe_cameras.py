"""Grab one frame from each UVC camera (and a synchronised pair) into captures/."""
import sys, time, os, cv2
OUT = os.path.join(os.path.dirname(__file__), "..", "captures")
CAMS = {0: (1920, 1080, "MJPG"), 6: (1920, 1080, "MJPG"), 2: (640, 480, "YUYV"), 4: (640, 480, "YUYV")}
def open_cam(i, w, h, fourcc):
    c = cv2.VideoCapture(i, cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    c.set(cv2.CAP_PROP_FRAME_WIDTH, w); c.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return c
stamp = time.strftime("%Y%m%d_%H%M%S")
for i, (w, h, f) in CAMS.items():
    c = open_cam(i, w, h, f)
    if not c.isOpened(): print(f"video{i}: cannot open"); continue
    for _ in range(15): c.read()           # let exposure settle
    t0 = time.time(); n = 0
    while time.time() - t0 < 1.0:
        ok, img = c.read(); n += ok
    if ok:
        p = f"{OUT}/video{i}_{stamp}.png"; cv2.imwrite(p, img)
        print(f"video{i}: OK {img.shape[1]}x{img.shape[0]}  ~{n} fps  -> {os.path.basename(p)}")
    else: print(f"video{i}: opened but no frame")
    c.release()
