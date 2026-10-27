"""Source-only research editors, deliberately absent from the control EXE."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run():
    if '--record-training-video' in sys.argv:
        from rehand.training.video_window import run as run_video
        return run_video()
    if '--training-data' in sys.argv:
        from rehand.training.window import run as run_training
        return run_training()
    raise SystemExit('Choose --record-training-video or --training-data')


if __name__ == '__main__':
    raise SystemExit(run())
