# Stable, well-separated colour per track ID (golden-ratio hue steps). Same file as ~/WHAM/WHAM/id_colors.py,
# so a given track ID has the same colour in the SAM 3D Body and WHAM videos.
import colorsys


def id_color_rgb(track_id):
    """RGB floats in [0, 1]."""
    hue = (int(track_id) * 0.61803398875) % 1.0
    return colorsys.hsv_to_rgb(hue, 0.70, 0.95)


def id_color_bgr(track_id):
    """BGR ints in [0, 255] for OpenCV drawing."""
    r, g, b = id_color_rgb(track_id)
    return int(b * 255), int(g * 255), int(r * 255)
