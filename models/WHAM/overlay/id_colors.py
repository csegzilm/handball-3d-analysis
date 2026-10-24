# Stable, well-separated colour per track ID (golden-ratio hue steps), shared by sam2_track.py and run_video.py.
import colorsys


def id_color_rgb(track_id):
    """RGB floats in [0, 1]."""
    hue = (int(track_id) * 0.61803398875) % 1.0
    return colorsys.hsv_to_rgb(hue, 0.70, 0.95)


def id_color_bgr(track_id):
    """BGR ints in [0, 255] for OpenCV drawing."""
    r, g, b = id_color_rgb(track_id)
    return int(b * 255), int(g * 255), int(r * 255)
