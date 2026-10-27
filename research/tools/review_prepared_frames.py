"""Open the latest prepared annotation batch, with no camera or system mouse."""
import argparse
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))


def run(root=None,*,smoke=False):
    from PySide6.QtGui import QFont,QFontDatabase
    from PySide6.QtWidgets import QApplication
    from rehand.presentation import Snapshot
    from rehand.training.window import TrainingWindow
    from rehand.training.review_location import locate_review
    root,pointer=locate_review(root)
    app=QApplication.instance() or QApplication(sys.argv)
    if smoke:QFontDatabase.addApplicationFont('C:/Windows/Fonts/segoeui.ttf')
    app.setFont(QFont('Segoe UI',10))
    class Service:
        def latest(self):return Snapshot(stage='Просмотр подготовленных кадров')
        def close(self):pass
    window=TrainingWindow(Service(),root,review_only=True)
    window.setWindowTitle('reHand · Проверка подготовленных кадров')
    if pointer.get('pilot_session'):window.refresh_sessions(pointer['pilot_session'])
    window.show();available=app.primaryScreen().availableGeometry()
    window.resize(min(1180,available.width()),min(820,available.height()))
    if smoke:
        app.processEvents()
        assert window.session is not None and window.record_button.isHidden() and window.camera_button.isHidden()
        target=ROOT/'artifacts/recorded-video-preparation/review-window.png'
        target.parent.mkdir(parents=True,exist_ok=True);assert window.grab().save(str(target))
        example=next(i for i,r in enumerate(window.session.data['frames']) if sum(bool(p[2]) for p in r['keypoints'])>=3)
        window.slider.setValue(example);app.processEvents()
        assert window.canvas.editable and window.grab().save(str(target.with_name('review-annotated-frame.png')))
        window.close();app.processEvents();print('Prepared review smoke: OK');return 0
    return app.exec()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path);parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    try:raise SystemExit(run(args.root,smoke=args.smoke))
    except Exception:
        log=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'reHand'/'prepared-review-error.log'
        log.parent.mkdir(parents=True,exist_ok=True);log.write_text(traceback.format_exc(),encoding='utf8')
        if sys.stderr is not None:traceback.print_exc()
        else:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None,'Не удалось открыть подготовленные кадры. Подробности: '+str(log),'reHand',0x10)
        raise SystemExit(1)
