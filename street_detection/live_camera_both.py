from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import cv2

DATA_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROAD = DATA_ROOT / "runs" / "road_sidewalk_yolo26n" / "weights" / "best.pt"
DEFAULT_COCO = DATA_ROOT / "yolo26n.pt"


class Picamera2Capture:
    """VideoCapture-like wrapper for Raspberry Pi CSI cameras (libcamera / imx708)."""

    def __init__(self, width: int, height: int) -> None:
        from picamera2 import Picamera2

        self._picam = Picamera2()
        cfg = self._picam.create_preview_configuration(
            main={"size": (width, height), "format": "RGB888"}
        )
        self._picam.configure(cfg)
        self._picam.start()
        time.sleep(1.0)
        self._open = True
        print(f"[Camera] picamera2 {width}x{height}", flush=True)

    def isOpened(self) -> bool:
        return self._open

    def read(self) -> tuple[bool, Any]:
        if not self._open:
            return False, None
        try:
            frame = self._picam.capture_array()
            return True, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        except Exception:
            return False, None

    def release(self) -> None:
        if not self._open:
            return
        try:
            self._picam.stop()
        except Exception:
            pass
        self._open = False


def _picamera2_available() -> bool:
    try:
        import picamera2  # noqa: F401

        return True
    except Exception:
        return False


def _use_picamera2(device_path: str | None) -> bool:
    env = os.environ.get("DARB_USE_PICAMERA2", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    if device_path and device_path.strip().lower() in ("picamera2", "libcamera", "csi"):
        return True
    return False


def _camera_size() -> tuple[int, int]:
    w = int(os.environ.get("DARB_CAMERA_WIDTH", "640"))
    h = int(os.environ.get("DARB_CAMERA_HEIGHT", "480"))
    return max(160, w), max(120, h)


def _open_picamera2_capture() -> Picamera2Capture:
    if not _picamera2_available():
        raise RuntimeError(
            "picamera2 not found. On Raspberry Pi: sudo apt install python3-picamera2\n"
            "Then recreate venv: python3 -m venv .venv --system-site-packages\n"
            "Or set DARB_USE_PICAMERA2=0 and use a USB webcam with V4L2."
        )
    w, h = _camera_size()
    return Picamera2Capture(w, h)


def open_capture(camera_index: int, device_path: str | None) -> Any:
    """Open webcam (V4L2/USB) or Pi CSI camera (picamera2 when DARB_USE_PICAMERA2=1)."""
    if _use_picamera2(device_path):
        return _open_picamera2_capture()

    if device_path:
        cap = cv2.VideoCapture(device_path, cv2.CAP_V4L2)
        if cap.isOpened():
            return cap
        cap.release()
    cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if cap.isOpened():
        return cap
    cap.release()
    return cv2.VideoCapture(camera_index)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run road-sidewalk + COCO YOLO26 live on camera in one window."
    )
    p.add_argument("--camera", type=int, default=0, help="Camera index (0, 1, ...).")
    p.add_argument(
        "--device-path",
        type=str,
        default=None,
        help="Optional V4L2 device, e.g. /dev/video0 (overrides --camera if set).",
    )
    p.add_argument("--road-weights", type=Path, default=DEFAULT_ROAD)
    p.add_argument("--coco-weights", type=Path, default=DEFAULT_COCO)
    p.add_argument("--conf-road", type=float, default=0.15)
    p.add_argument("--conf-coco", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def draw_results(frame, result, color, prefix: str) -> None:
    if result.boxes is None:
        return
    names = result.names
    for i in range(len(result.boxes)):
        x1, y1, x2, y2 = map(int, result.boxes.xyxy[i].tolist())
        conf = float(result.boxes.conf[i].item())
        cls_id = int(result.boxes.cls[i].item())
        label = f"{prefix}:{names[cls_id]} {conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_txt = max(0, y1 - th - 6)
        cv2.rectangle(frame, (x1, y_txt), (x1 + tw + 6, y_txt + th + 6), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 3, y_txt + th + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def main() -> None:
    from ultralytics import YOLO

    args = parse_args()
    if not args.road_weights.exists():
        raise FileNotFoundError(f"Road weights not found: {args.road_weights}")
    if not args.coco_weights.exists():
        raise FileNotFoundError(f"COCO weights not found: {args.coco_weights}")

    road_model = YOLO(str(args.road_weights))
    coco_model = YOLO(str(args.coco_weights))

    cap = open_capture(args.camera, args.device_path)
    if not cap.isOpened():
        hint = (
            "\nTips:\n"
            "  - Pi CSI camera: set DARB_USE_PICAMERA2=1 in .env (OpenCV/V4L2 often times out on imx708)\n"
            "  - USB webcam: --device-path /dev/video0\n"
            "  - Try another index: --camera 1\n"
            "  - Ensure no other app is using the camera; add user to group: sudo usermod -aG video $USER (then re-login)\n"
            "  - List devices: ls -la /dev/video*\n"
        )
        raise RuntimeError(f"Cannot open camera (index={args.camera}, path={args.device_path!r}).{hint}")

    print("Running both models live. Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        road_res = road_model.predict(
            source=frame,
            conf=args.conf_road,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]
        coco_res = coco_model.predict(
            source=frame,
            conf=args.conf_coco,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]

        # Green for road-sidewalk, blue for COCO.
        draw_results(frame, road_res, (0, 180, 0), "RS")
        draw_results(frame, coco_res, (30, 144, 255), "COCO")

        cv2.imshow("Street Detection (RS + COCO)", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
