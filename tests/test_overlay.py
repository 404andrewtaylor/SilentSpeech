from silentspeech.vision.overlay import map_native_point_to_display, map_native_roi_to_display


def test_mirrored_display_puts_box_on_selfie_mouth_side():
    """Native mouth in the right half must appear on the left in selfie view."""
    x0, y0, x1, y1 = map_native_roi_to_display(
        400,
        300,
        500,
        400,
        640,
        480,
        640,
        480,
        640,
        480,
        object_fit="cover",
        mirror_x=True,
    )
    native_cx = 450
    display_cx = (x0 + x1) / 2
    assert native_cx > 320
    assert display_cx < 320
    assert abs(((y0 + y1) / 2) - 350) < 1
    unmirrored = map_native_roi_to_display(
        400,
        300,
        500,
        400,
        640,
        480,
        640,
        480,
        640,
        480,
        object_fit="cover",
        mirror_x=False,
    )
    assert (unmirrored[0] + unmirrored[2]) / 2 > 320


def test_cover_object_fit_crops_x_keeps_y_for_wide_video():
    # 1280x720 video in a 640x480 (4:3) element, cover: scale = 480/720.
    x0, y0, x1, y1 = map_native_roi_to_display(
        640 - 40,
        360 - 40,
        640 + 40,
        360 + 40,
        1280,
        720,
        1280,
        720,
        640,
        480,
        object_fit="cover",
        mirror_x=False,
    )
    scale = 480 / 720
    ox = (640 - 1280 * scale) / 2
    assert abs(((x0 + x1) / 2) - (640 * scale + ox)) < 1
    assert abs(((y0 + y1) / 2) - 360 * scale) < 1


def test_cover_plus_mirror_flips_after_object_fit():
    x0, y0, x1, y1 = map_native_roi_to_display(
        960,
        400,
        1040,
        480,
        1280,
        720,
        1280,
        720,
        640,
        480,
        object_fit="cover",
        mirror_x=True,
    )
    plain = map_native_roi_to_display(
        960,
        400,
        1040,
        480,
        1280,
        720,
        1280,
        720,
        640,
        480,
        object_fit="cover",
        mirror_x=False,
    )
    assert abs(x0 - (640 - plain[2])) < 1e-6
    assert abs(x1 - (640 - plain[0])) < 1e-6
    assert abs(y0 - plain[1]) < 1e-6
    cx = (x0 + x1) / 2
    assert cx < 320  # right-native mouth → left in selfie


def test_jpeg_frame_size_scales_onto_video():
    # Backend JPEG 320x240, video element 640x480, 1:1 display.
    x0, y0, x1, y1 = map_native_roi_to_display(
        200,
        120,
        240,
        160,
        320,
        240,
        640,
        480,
        640,
        480,
        object_fit="cover",
        mirror_x=False,
    )
    assert abs(((x0 + x1) / 2) - 440) < 1
    assert abs(((y0 + y1) / 2) - 280) < 1


def test_mirrored_point_matches_roi_corner():
    px, py = map_native_point_to_display(
        500,
        350,
        640,
        480,
        640,
        480,
        640,
        480,
        object_fit="cover",
        mirror_x=True,
    )
    assert abs(px - (640 - 500)) < 1e-6
    assert abs(py - 350) < 1e-6
