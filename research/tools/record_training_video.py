"""Launch the dedicated live video recorder; report startup errors for pyw users."""
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    try:
        from rehand.training.video_window import run
        return run()
    except Exception:
        log=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'reHand'/'video-recorder-error.log'
        log.parent.mkdir(parents=True,exist_ok=True);log.write_text(traceback.format_exc(),encoding='utf8')
        if sys.stderr is not None:traceback.print_exc()
        if sys.stderr is None:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None,'Не удалось запустить запись. Подробности: '+str(log),'reHand',0x10)
        return 1


if __name__=='__main__':raise SystemExit(main())
