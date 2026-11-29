"""Start the dual-camera web stream. Run on the Pi: python scripts/run_web.py [config.yaml]

Pages: /  live view,  /calibrate  calibration capture,  /rectified  calibration check,
       /depth  distance measurement,  /objects  detections with distances,
       /status  camera state (JSON).
"""

import argparse
import os
import socket
import sys
from pathlib import Path

# Show only warnings and errors from libcamera (set before picamera2 is imported), so real
# problems aren't buried in INFO lines.
os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:WARN")

from stereovision.calibration.board import make_board
from stereovision.calibration.capture import CaptureStore, capture_meta
from stereovision.calibration.io import camera_mismatch, load_calibration
from stereovision.camera.exposure import ExposureLink
from stereovision.camera.picam import PicamSource, sync_timeout_for
from stereovision.camera.stereo_rig import StereoRig
from stereovision.config import DEFAULT_CONFIG_PATH, CameraConfig, load_config
from stereovision.depth.engine import DepthEngine, DepthWorker
from stereovision.depth.rectify import Rectifier
from stereovision.detection.worker import DetectionWorker
from stereovision.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAPTURE_DIR = ROOT / "calibration" / "captures"
DEFAULT_CALIBRATION = ROOT / "calibration" / "stereo.npz"


def make_source(cam: CameraConfig, camera_num: int, sync_role: str,
                exposure_link: ExposureLink | None = None) -> PicamSource:
    """sync_role "server" = left camera (also exposure leader), "client" = right camera."""
    return PicamSource(
        camera_num,
        cam.width,
        cam.height,
        sensor_size=cam.sensor_size,
        frame_rate=cam.frame_rate,
        lens_position=cam.lens_position,
        sync=sync_role if cam.sync else "off",
        exposure_link=exposure_link,
        exposure_role="leader" if sync_role == "server" else "follower",
    )


def load_rectifier(path: Path, camera_meta: dict) -> Rectifier | None:
    """Rectifier from a calibration file, or None (with a message) if missing or stale."""
    if not path.exists():
        print(f"No calibration at {path} - /rectified disabled (run scripts/calibrate.py)")
        return None
    cal = load_calibration(path)
    mismatch = camera_mismatch(cal, camera_meta)
    if mismatch:
        print(f"Ignoring {path}: {mismatch}")
        return None
    print(f"Loaded calibration {path} (baseline {cal.baseline_mm:.1f} mm)")
    return Rectifier(cal)


def load_detector(cfg):
    """YOLO-E detector from its NCNN export, or None (with a message) if unavailable."""
    if not cfg.enabled:
        return None
    from stereovision.detection.yoloe import YoloeDetector, check_export, export_path

    path = export_path(cfg, ROOT)
    problem = check_export(path, cfg)
    if problem:
        print(f"Object detection disabled: {problem}")
        return None
    print(f"Loaded detector {path.name} ({len(cfg.classes)} classes)")
    return YoloeDetector(path, cfg)


def lan_ip() -> str:
    """This Pi's address on the local network (no packets are sent), or a placeholder."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))  # reserved test address; only picks the route
            return s.getsockname()[0]
    except OSError:
        return "<pi-address>"


def print_remote_hint(host: str, port: int, local_port: int = 5050) -> None:
    """Explain how to reach a loopback-only server from another computer.

    Flask's own "Running on http://127.0.0.1:..." line is from the Pi's point of view,
    so it only works in a browser on the Pi itself.
    """
    if host not in ("127.0.0.1", "localhost"):
        return
    user = os.environ.get("USER") or "pi"
    print(f"On this Pi: open http://127.0.0.1:{port}\n"
          f"From your PC: run  ssh -L {local_port}:127.0.0.1:{port} {user}@{lan_ip()}\n"
          f"              in PowerShell, keep it open, then open http://127.0.0.1:{local_port}",
          flush=True)


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # Like the web server itself, ignore connections closed moments ago (TIME_WAIT);
        # only a program actually listening on the port makes the bind fail.
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--captures", type=Path, default=DEFAULT_CAPTURE_DIR,
                        help="folder for calibration image pairs")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION,
                        help="stereo calibration file (.npz) for /rectified")
    args = parser.parse_args()
    cfg = load_config(args.config)

    # Check the port BEFORE opening the cameras: if it's taken, another run_web.py is almost
    # certainly running and holding the cameras too.
    if port_in_use(cfg.web.host, cfg.web.port):
        print(f"ERROR: port {cfg.web.port} is already in use - another run_web.py is probably "
              "still running (and holding the cameras).\n"
              "Stop it with Ctrl+C in its terminal, or:  pkill -f run_web.py")
        return 1

    cam = cfg.camera
    left_num, right_num = cam.camera_indices
    exposure_link = ExposureLink() if cam.match_exposure else None
    rig = StereoRig(
        make_source(cam, left_num, "server", exposure_link),
        make_source(cam, right_num, "client", exposure_link),
        rotation=cam.rotation,
        max_pair_dt_ns=int(cam.max_pair_dt_ms * 1e6),
    )
    meta = capture_meta(cam, cfg.board)
    store = CaptureStore(args.captures, meta)
    rectifier = load_rectifier(args.calibration, meta["camera"])
    depth_worker = detection_worker = None
    if rectifier is not None:
        # One DepthEngine per worker: a StereoSGBM matcher must not be shared between threads.
        depth_worker = DepthWorker(rig, DepthEngine.from_rectifier(rectifier, cfg.depth))
        detector = load_detector(cfg.detection)
        if detector is not None:
            detection_worker = DetectionWorker(
                rig, DepthEngine.from_rectifier(rectifier, cfg.depth), detector
            )
            # While /objects is open, /depth shows the detection worker's depth maps
            # instead of computing its own, so detection keeps the CPU to itself.
            depth_worker.defer_to = detection_worker
    elif cfg.detection.enabled:
        print("Object detection disabled: it needs a calibration for distances")
    rig.start()
    print("Starting cameras (software sync takes a few seconds)...", flush=True)
    # Sync needs a fixed number of frames, so allow longer at low frame rates.
    problem = rig.wait_until_running(timeout=sync_timeout_for(cfg.camera.frame_rate) + 10)
    if problem:
        rig.stop()
        print(f"ERROR: {problem}")
        if "busy" in problem.lower() or "did not complete" in problem.lower():
            print("The cameras are in use by another program. Stop it, e.g.:  "
                  "pkill -f run_web.py")
        return 1
    print("Cameras running and in sync.", flush=True)
    for worker in (depth_worker, detection_worker):
        if worker is not None:
            worker.start()
    try:
        app = create_app(rig, cfg.web.jpeg_quality, board=make_board(cfg.board), store=store,
                         preview_scale=cfg.web.preview_scale, max_fps=cfg.web.max_fps,
                         rectifier=rectifier,
                         depth_worker=depth_worker, depth_cfg=cfg.depth,
                         detection_worker=detection_worker, model_name=cfg.detection.model,
                         exposure_link=exposure_link, camera_cfg=cfg.camera)
        print_remote_hint(cfg.web.host, cfg.web.port)
        app.run(host=cfg.web.host, port=cfg.web.port, threaded=True, use_reloader=False)
    finally:
        for worker in (detection_worker, depth_worker):
            if worker is not None:
                worker.stop()
        rig.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
