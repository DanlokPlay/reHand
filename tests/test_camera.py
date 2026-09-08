from rehand.camera import choose_best_resolution


def test_exact_resolution_wins_in_priority_order():
    attempts = [
        (3840, 2160, 640, 480),
        (1920, 1080, 1920, 1080),
        (1280, 720, 1280, 720),
    ]
    assert choose_best_resolution(attempts) == (1920, 1080)


def test_largest_actual_resolution_is_fallback():
    attempts = [
        (3840, 2160, 640, 480),
        (1920, 1080, 1280, 720),
        (1280, 720, 1024, 768),
    ]
    assert choose_best_resolution(attempts) == (1280, 720)
