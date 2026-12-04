"""E5 live demo: run a trained model on a webcam or phone IP-camera stream and measure speed.

A background thread keeps only the newest frame, so detections never lag behind a growing queue of old
frames. For each processed frame we record the model's processing time and the overall frame rate.
A summary row is appended to results/stream_latency.csv.

Usage:
    python scripts/stream_latency.py --weights yolo11n.pt --source 0                    # webcam
    python scripts/stream_latency.py --weights <best.pt> --source http://<ip>:8080/video # IP Webcam app
    Press q in the window to stop early (default: 60 s).
"""

import argparse
import csv
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stream_latency.csv"
FIELDS = ["time", "source", "weights", "half", "frames", "seconds", "fps", "process_ms_median",
          "process_ms_p95", "width", "height"]


class LatestFrame:
    """Reads a stream in a thread and keeps only the most recent frame."""

    def __init__(self, source):
        self.cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open source {source}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.running = None, True
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame

    def get(self):
        with self.lock:
            frame, self.frame = self.frame, None
        return frame

    def close(self):
        self.running = False
        self.cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="model weights, e.g. results/runs/<run>/weights/best.pt")
    parser.add_argument("--source", default="0", help="camera index or stream URL")
    parser.add_argument("--seconds", type=float, default=60, help="measurement duration")
    parser.add_argument("--half", action="store_true", help="FP16 inference")
    parser.add_argument("--no-show", action="store_true", help="do not open a window")
    args = parser.parse_args()

    from ultralytics import RTDETR, YOLO

    model = (RTDETR if "rtdetr" in args.weights.lower() else YOLO)(args.weights)
    stream = LatestFrame(args.source)
    times, shape = [], None
    start = time.time()
    try:
        while time.time() - start < args.seconds:
            frame = stream.get()
            if frame is None:
                time.sleep(0.001)
                continue
            shape = frame.shape
            t0 = time.perf_counter()
            result = model.predict(frame, half=args.half, verbose=False)[0]
            times.append((time.perf_counter() - t0) * 1000)
            if not args.no_show:
                cv2.imshow("Detection (q to quit)", result.plot())
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        stream.close()
        cv2.destroyAllWindows()

    if len(times) < 10:
        raise SystemExit("Too few frames received to measure.")
    times = times[5:]  # drop warm-up frames
    elapsed = time.time() - start
    row = {"time": datetime.now().isoformat(timespec="seconds"), "source": args.source, "weights": args.weights,
           "half": args.half, "frames": len(times), "seconds": round(elapsed, 1),
           "fps": round(len(times) / elapsed, 1), "process_ms_median": round(statistics.median(times), 1),
           "process_ms_p95": round(statistics.quantiles(times, n=20)[18], 1),
           "width": shape[1], "height": shape[0]}
    new = not OUT.exists()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
