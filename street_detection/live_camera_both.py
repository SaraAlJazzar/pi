from __future__ import annotations

import argparse
from pathlib import Path

import cv2

DATA_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROAD = DATA_ROOT / "runs" / "road_sidewalk_yolo26n" / "weights" / "best.pt"
DEFAULT_COCO = DATA_ROOT / "yolo26n.pt"


def open_capture(camera_index: int, device_path: str | None) -> cv2.VideoCapture:
    """Open webcam on Linux reliably (default backend often fails; V4L2 works)."""
    if device_path:
        cap = cv2.VideoCapture(device_path, cv2.CAP_V4L2)
        if cap.isOpened():
            return cap
        cap.release()
    cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if cap.isOpened():
        return cap
    cap.release()
    cap = cv2.VideoCapture(camera_index)
    return cap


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
            "  - Try: --device-path /dev/video0\n"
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
