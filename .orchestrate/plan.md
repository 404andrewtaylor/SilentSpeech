# Face-not-visible + mirrored preview

## Change
- Distinguish detector-not-loaded / camera-off / no-face / mouth-crop-failed.
- `face_in_frame` follows landmarks, not a 20px mouth ROI gate (tiny faces were reported as not visible).
- Save a take if a majority of frames have a usable mouth crop; retry only if they do not.
- Mirror webcam preview (CSS `scaleX(-1)`); keep native frames for MediaPipe/recording.
- Live green/red face status on Record before Space.

## Acceptance commands
- `pytest -q`
- Server restarted: `python3 -m silentspeech` on port 8765
- User refreshes `http://127.0.0.1:8765/?tab=record`

## Re-plan if
- MediaPipe cannot import or model file missing after restart
- pytest fails on detection/recording tests twice
