"""Owned second-process test window; no camera, keyboard or mouse injection."""
import argparse
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication,QLabel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--seconds',type=float,required=True)
args = parser.parse_args()
app = QApplication([])
window = QLabel('reHand: проверка управления при открытом другом окне\nИспользуется виртуальная мышь и сохранённый кадр.')
window.setWindowTitle('reHand · проверка другого окна')
window.resize(1280,850)
window.showMaximized()
window.raise_()
window.activateWindow()
QTimer.singleShot(round(args.seconds*1000),window.close)
app.exec()
