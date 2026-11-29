"""Calibration capture page: live view with detected board corners, manual and auto capture."""

from __future__ import annotations

import threading

import cv2
from flask import Blueprint, jsonify, render_template

from stereovision.calibration.capture import (
    GOOD_TILT_DEG,
    AutoCapture,
    CaptureStore,
    board_tilt_deg,
    check_pair,
    detect_pair,
    detect_view,
    draw_view,
    expected_focal_px,
)
from stereovision.camera.stereo_rig import StereoRig
from stereovision.web.stream import SharedRenderer, picture_response


def create_blueprint(
    rig: StereoRig,
    board: cv2.aruco.CharucoBoard,
    store: CaptureStore,
    min_common: int = 8,
    jpeg_quality: int = 80,
    preview_scale: float = 1.0,
) -> Blueprint:
    bp = Blueprint("calibrate", __name__, url_prefix="/calibrate")
    lock = threading.Lock()
    nominal_focal = expected_focal_px(store.camera_meta)

    def tilt(view, image) -> float | None:
        """Board tilt estimated with the nominal lens (no calibration needed yet)."""
        h, w = image.shape[:2]
        return board_tilt_deg(board, view, (w, h), nominal_focal or 0.8 * max(w, h))

    # Seed auto-capture with the poses already on disk, so it won't re-save them.
    saved_lefts = [(detect_view(board, left), left) for left, _ in store.load_pairs()]
    auto = AutoCapture(saved_views=[view for view, _ in saved_lefts])
    # Left-camera tilt of each saved pair, in save order (undo pops the last one).
    saved_tilts = [tilt(view, image) for view, image in saved_lefts]
    state = {"auto": False, "last": None}

    def save(pair, det) -> dict:
        """Save a pair; caller holds the lock. Returns the JSON result."""
        reason = check_pair(det, min_common)
        result = dict(left=det.left.count, right=det.right.count, common=det.common)
        if reason is None:
            try:
                result["index"] = store.save(pair.left.image, pair.right.image)
                auto.saved(det.left)
                result["tilt"] = tilt(det.left, pair.left.image)
                saved_tilts.append(result["tilt"])
            except (ValueError, OSError) as exc:
                reason = str(exc)
        result.update(saved=reason is None, reason=reason, count=store.count())
        if reason is None:
            state["last"] = result
        return result

    def render_overlay(pair):
        det = detect_pair(board, pair.left.image, pair.right.image)
        good = check_pair(det, min_common) is None
        with lock:
            if state["auto"] and auto.update(det, pair.left.image.shape[1]):
                save(pair, det)
        return (draw_view(pair.left.image, det.left, good, tilt(det.left, pair.left.image)),
                draw_view(pair.right.image, det.right, good, tilt(det.right, pair.right.image)))

    # One render per frame shared by the left and right picture streams, so corner
    # detection (and auto-capture) runs once per frame, not once per picture.
    overlay = SharedRenderer(rig.latest, lambda pair: pair.left.timestamp_ns, render_overlay)

    @bp.route("/")
    def page():
        return render_template("calibrate.html", count=store.count(), folder=str(store.folder),
                               good_tilt=GOOD_TILT_DEG)

    @bp.route("/video/<int:index>")
    def video(index: int):
        # Corner detection costs ~30-60 ms per pair, so the preview runs at a lower rate.
        # Auto-capture runs inside these streams: it works while the page is open.
        return picture_response(overlay, index, 2, jpeg_quality, preview_scale, max_fps=10)

    @bp.route("/state")
    def get_state():
        with lock:
            tilted = sum(1 for t in saved_tilts if t is not None and t >= GOOD_TILT_DEG)
            return jsonify(count=store.count(), mismatch=store.meta_mismatch(), auto=state["auto"],
                           message=auto.message if state["auto"] else None, last=state["last"],
                           tilted=tilted)

    @bp.route("/auto/<mode>", methods=["POST"])
    def set_auto(mode: str):
        if mode not in ("on", "off"):
            return jsonify(error="mode must be on or off"), 400
        with lock:
            state["auto"] = mode == "on"
        return jsonify(auto=state["auto"])

    @bp.route("/capture", methods=["POST"])
    def capture():
        pair = rig.latest()
        if pair is None:
            return jsonify(saved=False, reason="no synchronised frame pair yet",
                           count=store.count())
        det = detect_pair(board, pair.left.image, pair.right.image)
        with lock:
            return jsonify(save(pair, det))

    @bp.route("/undo", methods=["POST"])
    def undo():
        with lock:
            removed = store.remove_last()
            if removed is not None:
                auto.forget_last()
                if saved_tilts:
                    saved_tilts.pop()
        return jsonify(removed=removed, count=store.count())

    return bp
