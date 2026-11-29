import cv2
import numpy as np
import pytest

from conftest import wait_for
from stereovision.calibration.board import make_board, object_points
from stereovision.calibration.capture import (
    CaptureStore,
    ViewDetection,
    board_tilt_deg,
    capture_meta,
    check_pair,
    detect_pair,
    detect_view,
    draw_view,
    expected_focal_px,
)
from stereovision.camera import FakeSource
from stereovision.config import BoardConfig, CameraConfig
from stereovision.web.app import create_app

BOARD_CFG = BoardConfig()
BOARD = make_board(BOARD_CFG)


def board_image(width=640, height=480, shift=0):
    """BGR image with the board on a white background, optionally shifted sideways."""
    gray = BOARD.generateImage((540, 360), marginSize=0, borderBits=1)
    img = np.full((height, width), 255, np.uint8)
    y, x = (height - 360) // 2, (width - 540) // 2 + shift
    img[y : y + 360, x : x + 540] = gray
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def blank_image(width=640, height=480):
    return np.full((height, width, 3), 255, np.uint8)


META = capture_meta(CameraConfig(), BOARD_CFG)


def test_pair_with_board_in_both_views_is_good():
    det = detect_pair(BOARD, board_image(), board_image(shift=-40))
    assert det.left.count == det.right.count == det.common == 40
    assert check_pair(det, min_common=8) is None


def test_board_missing_in_one_view():
    det = detect_pair(BOARD, board_image(), blank_image())
    assert check_pair(det, 8) == "board not found in right image"


def test_too_few_common_corners():
    det = detect_pair(BOARD, board_image(), board_image())
    assert "only 40 corners" in check_pair(det, min_common=41)


def test_draw_view_keeps_original():
    img = board_image()
    det = detect_pair(BOARD, img, img).left
    out = draw_view(img, det, good=True)
    assert out.shape == img.shape and not np.array_equal(out, img)
    assert np.array_equal(img, board_image())


def projected_view(tilt_deg, focal=1000.0, size=(960, 1280)):
    """Board corners as a camera sees them: board 1 m away, turned tilt_deg about its y axis."""
    ids = np.arange(len(BOARD.getChessboardCorners()), dtype=np.int32).reshape(-1, 1)
    obj = object_points(BOARD, ids)
    centre = obj.reshape(-1, 3).mean(axis=0)
    rvec = np.array([0.0, np.radians(tilt_deg), 0.0])
    R = cv2.Rodrigues(rvec)[0]
    tvec = np.array([0.0, 0.0, 1000.0]) - R @ centre  # board centre on the optical axis
    K = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]])
    img, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    return ViewDetection(img.astype(np.float32), ids)


@pytest.mark.parametrize("tilt", [0, 15, 30, 45])
def test_board_tilt_estimate(tilt):
    assert board_tilt_deg(BOARD, projected_view(tilt), (960, 1280), 1000.0) == pytest.approx(
        tilt, abs=0.5)


def test_board_tilt_tolerates_wrong_focal():
    # Before calibration only the nominal focal length is known: 15% off still reads close.
    assert board_tilt_deg(BOARD, projected_view(30), (960, 1280), 1150.0) == pytest.approx(
        30, abs=4)


def test_board_tilt_needs_enough_corners():
    view = projected_view(30)
    few = ViewDetection(view.corners[:5], view.ids[:5])
    assert board_tilt_deg(BOARD, few, (960, 1280), 1000.0) is None
    assert board_tilt_deg(BOARD, ViewDetection(None, None), (960, 1280), 1000.0) is None


def test_board_tilt_from_straight_on_image():
    tilt = board_tilt_deg(BOARD, detect_view(BOARD, board_image()), (640, 480), 600.0)
    assert tilt is not None and tilt < 3


def test_draw_view_with_tilt_label():
    img = board_image()
    det = detect_view(BOARD, img)
    assert not np.array_equal(draw_view(img, det, True, tilt_deg=30.0), draw_view(img, det, True))


def test_expected_focal_px():
    meta = {"camera": {"sensor_size": [2304, 1296], "width": 1280}}
    assert expected_focal_px(meta) == pytest.approx(1254, abs=1)  # imx708 at 1280 px wide
    assert expected_focal_px({"camera": {"sensor_size": [4608, 2592], "width": 1280}}) is None


def test_store_saves_numbered_pairs(tmp_path):
    store = CaptureStore(tmp_path / "caps", META)
    assert store.count() == 0
    assert store.save(board_image(), board_image()) == 0
    assert store.save(board_image(), board_image()) == 1
    assert store.count() == 2
    assert (tmp_path / "caps" / "001_right.png").exists()
    left, right = store.load_pairs()[0]
    assert left.shape == (480, 640, 3)


def test_store_remove_last(tmp_path):
    store = CaptureStore(tmp_path, META)
    assert store.remove_last() is None
    store.save(blank_image(), blank_image())
    store.save(blank_image(), blank_image())
    assert store.remove_last() == 1
    assert store.count() == 1
    assert store.save(blank_image(), blank_image()) == 1  # numbering continues after undo


def test_store_refuses_mixed_settings(tmp_path):
    CaptureStore(tmp_path, META).save(blank_image(), blank_image())
    other = capture_meta(CameraConfig(lens_position=2.0), BoardConfig(square_mm=25, marker_mm=18))
    store = CaptureStore(tmp_path, other)
    mismatch = store.meta_mismatch()
    assert "board.square_mm" in mismatch and "camera.lens_position" in mismatch
    with pytest.raises(ValueError, match="different camera settings"):
        store.save(blank_image(), blank_image())


def test_store_same_settings_ok_after_reload(tmp_path):
    CaptureStore(tmp_path, META).save(blank_image(), blank_image())
    assert CaptureStore(tmp_path, capture_meta(CameraConfig(), BOARD_CFG)).meta_mismatch() is None


# --- web endpoints -------------------------------------------------------------------------

def make_client(running_rig, tmp_path, left_img, right_img):
    rig = running_rig(left=FakeSource([left_img], fps=100), right=FakeSource([right_img], fps=100))
    assert wait_for(lambda: rig.latest() is not None)
    store = CaptureStore(tmp_path, META)
    return create_app(rig, board=BOARD, store=store).test_client(), store


def test_capture_endpoint_saves_good_pair(running_rig, tmp_path):
    client, store = make_client(running_rig, tmp_path, board_image(), board_image(shift=-40))
    r = client.post("/calibrate/capture").get_json()
    assert r["saved"] is True and r["index"] == 0 and r["common"] == 40
    assert r["tilt"] is not None and r["tilt"] < 10  # flat test image: straight-on
    assert store.count() == 1
    assert client.get("/calibrate/state").get_json()["tilted"] == 0
    assert client.post("/calibrate/undo").get_json() == {"removed": 0, "count": 0}


def test_capture_endpoint_rejects_missing_board(running_rig, tmp_path):
    client, store = make_client(running_rig, tmp_path, board_image(), blank_image())
    r = client.post("/calibrate/capture").get_json()
    assert r["saved"] is False and "right" in r["reason"]
    assert store.count() == 0


def test_calibrate_page_and_overlay_stream(running_rig, tmp_path):
    client, _ = make_client(running_rig, tmp_path, board_image(), board_image())
    assert b"Capture (space)" in client.get("/calibrate/").data
    assert b">Calibration<" in client.get("/").data
    resp = client.get("/calibrate/video/0")
    assert next(resp.response).startswith(b"--frame\r\nContent-Type: image/jpeg")
    resp.close()


def test_calibration_disabled_without_board(running_rig):
    client = create_app(running_rig()).test_client()
    assert client.get("/calibrate/").status_code == 404
    assert b">Calibration<" not in client.get("/").data
