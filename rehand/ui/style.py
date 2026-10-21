STYLE = '''
QWidget { background: #10151d; color: #e4eaf3; font-family: "Segoe UI"; font-size: 13px; }
QMainWindow, QDialog { background: #10151d; }
QFrame#card { background: #19222e; border: 1px solid #2d3b4d; border-radius: 13px; }
QFrame#card QLabel, QFrame#card QCheckBox { background: transparent; }
QWidget#sliderField, QWidget#cardBody, QSlider { background: transparent; }
QLabel#brand { font-size: 25px; font-weight: 650; color: #edf3ff; }
QLabel#status { font-size: 20px; font-weight: 600; }
QLabel#statusBadge { color: #b2c7e5; background: #1b2a3c; border: 1px solid #334a65; border-radius: 12px; padding: 6px 12px; }
QLabel#pageTitle { font-size: 22px; font-weight: 600; padding: 4px 0; }
QLabel#sectionTitle { font-size: 14px; font-weight: 600; color: #dbe7fa; }
QLabel#muted { color: #9baec5; }
QLabel#value { color: #c3d9ff; font-weight: 600; }
QLabel#error { color: #f1c484; }
QPushButton { background: #25354b; border: 1px solid #415976; border-radius: 8px; padding: 7px 13px; }
QPushButton:hover { background: #354e6d; border-color: #91b5f4; color: #ffffff; }
QPushButton:pressed { background: #1c2a3e; border-color: #b9d2ff; }
QPushButton:focus { border: 2px solid #b5ceff; }
QPushButton:disabled { background: #1b2532; color: #78899f; border-color: #2e3b4d; }
QPushButton#primary { background: #8ab0ff; color: #101e35; border: 1px solid #8ab0ff; font-weight: 600; padding: 10px 17px; }
QPushButton#primary:hover { background: #b1cbff; border-color: #d4e3ff; color: #0b172b; }
QPushButton#primary:pressed { background: #6895ed; border-color: #c1d6ff; }
QPushButton#primary:focus { border: 2px solid #e2ecff; }
QPushButton#primary:disabled { background: #33445e; color: #91a2ba; border-color: #3e526f; }
QPushButton#quiet, QPushButton#disclosure { background: #172230; border-color: #364a64; }
QPushButton#quiet:hover, QPushButton#disclosure:hover { background: #2a405b; border-color: #8eafdf; color: #ffffff; }
QPushButton#quiet:pressed, QPushButton#disclosure:pressed { background: #111e2d; border-color: #bed5ff; }
QPushButton#quiet:focus, QPushButton#disclosure:focus { border: 2px solid #b5ceff; }
QPushButton#disclosure:checked { background: #243b57; border-color: #6d95cb; }
QPushButton#quiet:disabled, QPushButton#disclosure:disabled { background: #18212c; color: #718197; border-color: #2a394c; }
QPushButton#nav { background: transparent; color: #a7b8cf; border: 1px solid transparent; padding: 9px 17px; }
QPushButton#nav:hover { background: #223349; color: #edf4ff; border-color: #466181; }
QPushButton#nav:pressed { background: #17273c; border-color: #a3c5fb; }
QPushButton#nav:checked { background: #293f60; color: #dceaff; border-color: #668dbd; }
QPushButton#nav:checked:hover { background: #37557f; border-color: #a1c2f3; }
QPushButton#nav:focus { border: 2px solid #b5ceff; }
QCheckBox { spacing: 10px; padding: 8px 0; }
QCheckBox::indicator { width: 18px; height: 18px; border: 1px solid #677f9e; border-radius: 5px; background: #152135; }
QCheckBox::indicator:hover { border: 2px solid #c0d7ff; background: #2d4768; }
QCheckBox::indicator:checked { background: #8aaff5; border: 1px solid #c6daff; }
QCheckBox:focus { color: #bcd5ff; }
QSlider::groove:horizontal { height: 5px; background: #3b506c; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #87aff8; border-radius: 2px; }
QSlider::handle:horizontal { background: #b5d0ff; width: 16px; margin: -6px 0; border-radius: 8px; }
QSlider::handle:horizontal:hover { background: #edf4ff; border: 2px solid #93b9ff; }
QSlider::handle:horizontal:pressed { background: #70a1ff; }
QSlider:focus { border: 1px solid #91b5f4; border-radius: 5px; }
QComboBox { background: #203149; border: 1px solid #486181; border-radius: 7px; padding: 8px 11px; min-height: 22px; }
QComboBox:hover { background: #2b4260; border-color: #99b9e7; }
QComboBox:focus { border: 2px solid #b5ceff; }
QComboBox:disabled { color: #7e8fa5; border-color: #304057; }
QComboBox QAbstractItemView { background: #1f3048; selection-background-color: #3c608c; padding: 4px; }
QDoubleSpinBox { background: #203149; border: 1px solid #486181; border-radius: 7px; padding: 8px 10px; min-height: 20px; }
QDoubleSpinBox:hover { border-color: #99b9e7; }
QDoubleSpinBox:focus { border: 2px solid #b5ceff; }
QDoubleSpinBox QLineEdit { background: transparent; }
QProgressBar { border: 0; border-radius: 4px; background: #263a52; min-height: 7px; max-height: 7px; }
QProgressBar::chunk { background: #91baff; border-radius: 4px; }
QScrollArea { border: 0; background: transparent; }
QScrollBar:vertical { background: #16202e; width: 9px; }
QScrollBar::handle:vertical { background: #4a6485; min-height: 28px; border-radius: 4px; }
QScrollBar::handle:vertical:hover { background: #8aaee0; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QTextBrowser { border: 0; background: #182332; padding: 14px; }
'''
