from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    # OpenCV colors use BGR order. Values below correspond to palette B.
    background: tuple[int, int, int] = (26, 9, 7)       # #07091A
    header: tuple[int, int, int] = (49, 22, 14)
    panel: tuple[int, int, int] = (61, 29, 19)           # #131D3D
    surface: tuple[int, int, int] = (71, 35, 23)         # #172347
    surface_hover: tuple[int, int, int] = (92, 48, 31)
    border: tuple[int, int, int] = (112, 69, 47)
    text: tuple[int, int, int] = (255, 243, 240)         # #F0F3FF
    muted: tuple[int, int, int] = (221, 183, 168)
    subtle: tuple[int, int, int] = (164, 130, 118)
    accent: tuple[int, int, int] = (255, 125, 71)        # #477DFF
    accent_blue: tuple[int, int, int] = (255, 177, 131)  # #83B1FF
    success: tuple[int, int, int] = (255, 205, 91)
    warning: tuple[int, int, int] = (77, 184, 255)       # #FFB84D
    danger: tuple[int, int, int] = (121, 110, 255)       # #FF6E79


THEME = Theme()
