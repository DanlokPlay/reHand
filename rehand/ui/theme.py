from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    background: tuple[int, int, int] = (25, 17, 8)
    header: tuple[int, int, int] = (36, 25, 10)
    panel: tuple[int, int, int] = (38, 27, 11)
    surface: tuple[int, int, int] = (50, 34, 17)
    surface_hover: tuple[int, int, int] = (67, 48, 28)
    border: tuple[int, int, int] = (72, 57, 42)
    text: tuple[int, int, int] = (246, 241, 233)
    muted: tuple[int, int, int] = (174, 151, 126)
    subtle: tuple[int, int, int] = (125, 105, 82)
    accent: tuple[int, int, int] = (191, 219, 56)
    accent_blue: tuple[int, int, int] = (248, 189, 56)
    success: tuple[int, int, int] = (153, 211, 52)
    warning: tuple[int, int, int] = (36, 191, 251)
    danger: tuple[int, int, int] = (87, 87, 239)


THEME = Theme()
