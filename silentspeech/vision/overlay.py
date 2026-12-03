"""Map a native-frame mouth ROI onto the CSS-mirrored video display.

Keep in sync with `mapNativeRectToDisplay` in silentspeech/static/app.js.
Backend / JPEG coordinates are unmirrored camera pixels. The <video>
preview is CSS `scaleX(-1)` (selfie) with object-fit cover/contain.
The overlay canvas is drawn in CSS display pixels with no CSS mirror.
"""

from __future__ import annotations


def map_native_roi_to_display(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    frame_w: float,
    frame_h: float,
    video_w: float,
    video_h: float,
    display_w: float,
    display_h: float,
    *,
    object_fit: str = "cover",
    mirror_x: bool = True,
) -> tuple[float, float, float, float]:
    """Return display-space (x0, y0, x1, y1) for a native-frame ROI."""
    if min(frame_w, frame_h, video_w, video_h, display_w, display_h) <= 0:
        return (0.0, 0.0, 0.0, 0.0)

    sx = video_w / frame_w
    sy = video_h / frame_h
    x0 *= sx
    x1 *= sx
    y0 *= sy
    y1 *= sy

    fit = (object_fit or "cover").strip().lower()
    if fit == "contain":
        scale = min(display_w / video_w, display_h / video_h)
    elif fit == "fill":
        dx0 = x0 * (display_w / video_w)
        dx1 = x1 * (display_w / video_w)
        dy0 = y0 * (display_h / video_h)
        dy1 = y1 * (display_h / video_h)
        if mirror_x:
            dx0, dx1 = display_w - dx1, display_w - dx0
        return (dx0, dy0, dx1, dy1)
    else:
        scale = max(display_w / video_w, display_h / video_h)

    drawn_w = video_w * scale
    drawn_h = video_h * scale
    ox = (display_w - drawn_w) / 2.0
    oy = (display_h - drawn_h) / 2.0
    dx0 = x0 * scale + ox
    dy0 = y0 * scale + oy
    dx1 = x1 * scale + ox
    dy1 = y1 * scale + oy
    if mirror_x:
        dx0, dx1 = display_w - dx1, display_w - dx0
    return (dx0, dy0, dx1, dy1)


def map_native_point_to_display(
    x: float,
    y: float,
    frame_w: float,
    frame_h: float,
    video_w: float,
    video_h: float,
    display_w: float,
    display_h: float,
    *,
    object_fit: str = "cover",
    mirror_x: bool = True,
) -> tuple[float, float]:
    x0, y0, x1, y1 = map_native_roi_to_display(
        x,
        y,
        x,
        y,
        frame_w,
        frame_h,
        video_w,
        video_h,
        display_w,
        display_h,
        object_fit=object_fit,
        mirror_x=mirror_x,
    )
    return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
