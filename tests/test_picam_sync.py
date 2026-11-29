import pytest

pytest.importorskip("picamera2")

from stereovision.camera.picam import sync_timeout_for  # noqa: E402


def test_sync_timeout_grows_at_low_frame_rates():
    # libcamera needs ~100 frames for SyncReady: 10 s at 10 fps, so 10 s was too short.
    assert sync_timeout_for(30) == 10.0
    assert sync_timeout_for(10) == pytest.approx(25.0)
    assert sync_timeout_for(10) > 100 / 10
