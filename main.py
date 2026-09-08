import os

from rehand.app import initialize_mediapipe, run


def _packaged_smoke_test() -> int:
    models = initialize_mediapipe()
    for model in (models[0], models[2], models[3]):
        close = getattr(model, "close", None)
        if close:
            close()
    return 0


if __name__ == "__main__":
    if os.environ.get("REHAND_PACKAGED_SMOKE") == "1":
        raise SystemExit(_packaged_smoke_test())
    raise SystemExit(run())
