import os


def packaged_smoke():
    import time
    from rehand.clock import monotonic
    import numpy as np
    from PySide6.QtWidgets import QApplication
    from rehand.hand.landmarker import AsyncHandLandmarker
    from rehand.ui.widgets import CursorScreen
    from rehand.hand.cursor import ScreenRect
    application = QApplication.instance() or QApplication([])
    screen = CursorScreen(ScreenRect(0, 0, 1920, 1080))
    screen.resize(320, 180)
    screen.present((960, 540))
    if screen.grab().isNull():
        raise RuntimeError('Интерфейс не отрисовался')
    from fractions import Fraction
    import av
    from rehand.camera.phone_video import H264Decoder
    encoder = av.CodecContext.create('libx264', 'w')
    encoder.width, encoder.height, encoder.pix_fmt = 320, 240, 'yuv420p'
    encoder.time_base = Fraction(1, 30)
    encoder.options = {'preset': 'ultrafast', 'tune': 'zerolatency', 'bf': '0'}
    encoded = []
    for index in range(3):
        frame = av.VideoFrame.from_ndarray(np.full((240, 320, 3), index*50, np.uint8), format='bgr24')
        frame.pts = index
        encoded.extend(encoder.encode(frame))
    encoded.extend(encoder.encode(None))
    decoder = H264Decoder()
    decoded = decoder.feed(b''.join(bytes(packet) for packet in encoded), monotonic())
    decoded.extend(decoder.finish(monotonic()))
    if len(decoded) != 3 or any(frame.image.shape != (240, 320, 3) for frame in decoded):
        raise RuntimeError('Видеопоток телефона не декодируется')
    for fresh_detection in (False,True):
        model = AsyncHandLandmarker(static_image_mode=fresh_detection)
        try:
            for index in range(8):
                model.submit(np.zeros((480, 640, 3), dtype=np.uint8), monotonic())
                time.sleep(.05)
            if model.latest() is None:
                raise RuntimeError('Модель не вернула результат')
        finally:
            model.close()
            if not model.wait_closed(5):
                raise RuntimeError('Модель не завершила работу')
    result = os.environ.get('REHAND_SMOKE_RESULT')
    if os.environ.get('REHAND_ADDON_SMOKE') == '1':
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace as NS
        from rehand.hand.refiner import HandRefiner
        from rehand.hand.finger_addons import FingerAddons
        from rehand.application import ApplicationService
        from rehand.settings import SettingsStore
        from rehand.ui.addons import AddonsDialog
        from rehand.virtual_mouse import VirtualMouse
        raw = NS(landmark=[NS(x=.3+(i%5)*.05,y=.3+(i//5)*.05,z=0.) for i in range(21)])
        image = np.zeros((480,640,3),np.uint8)
        refiner = HandRefiner()
        refined,elapsed = refiner.predict(image,raw)
        if len(refined.landmark)!=21 or elapsed<=0 or not all(np.isfinite([p.x,p.y,p.z]).all() for p in refined.landmark):
            raise RuntimeError('Optional refiner did not return finite hand points')
        addons = FingerAddons(factory=lambda:refiner)
        try:
            addons.configure(True,True)
            addons.observe(image,raw.landmark,monotonic())
            deadline = monotonic()+5
            while addons.samples()[2] is None and not addons.status()['error'] and monotonic()<deadline:
                time.sleep(.01)
            if addons.samples()[2] is None:
                raise RuntimeError('Addon worker failed: '+addons.status()['error'])
        finally:
            addons.close()
            if not addons.wait_closed(5): raise RuntimeError('Addon worker did not stop')
        bounds = ScreenRect(0,0,1920,1080)
        with tempfile.TemporaryDirectory() as folder:
            service = ApplicationService(bounds,VirtualMouse(bounds),store=SettingsStore(Path(folder)/'settings.json'))
            service.begin_configuration()
            dialog = AddonsDialog(service)
            try:
                dialog.show()
                dialog.refiner.setChecked(True)
                dialog.flow.setChecked(True)
                application.processEvents()
                if dialog.grab().isNull() or not service.settings.hand_refiner or not service.settings.finger_flow:
                    raise RuntimeError('Addon switches did not work')
            finally:
                dialog.close()
                service.close()
                service._settings_writer.shutdown(wait=True)
    if os.environ.get('REHAND_VISIBLE_CONTACT_SMOKE') == '1':
        from types import SimpleNamespace
        from rehand.hand.gestures import observe_gestures
        points = [SimpleNamespace(x=.4+.01*i,y=.5,z=0.) for i in range(21)]
        points[0] = SimpleNamespace(x=.5,y=.8,z=0.)
        points[4] = SimpleNamespace(x=.45,y=.4,z=-.1)
        points[8] = SimpleNamespace(x=.46,y=.4,z=.8)
        hand = SimpleNamespace(landmark=points)
        if observe_gestures(hand,frame_aspect=4/3).pinch_pressed:
            raise RuntimeError('Smoke input must disagree in depth')
        if not observe_gestures(hand,frame_aspect=4/3,visible_contact=True).pinch_pressed:
            raise RuntimeError('Visible contact did not activate')
        points[8] = SimpleNamespace(x=.7,y=.4,z=.8)
        opened = observe_gestures(hand,frame_aspect=4/3,visible_contact=True,
                                  already_pressed=True,dragging=True)
        if opened.pinch_pressed or not opened.pinch_released:
            raise RuntimeError('Visible opening did not release')
    if os.environ.get('REHAND_FRAMING_SMOKE') == '1':
        import tempfile
        from pathlib import Path
        from rehand.application import ApplicationService
        from rehand.settings import SettingsStore
        from rehand.virtual_mouse import VirtualMouse
        from rehand.ui.camera_page import CameraPage
        from rehand.ui.camera_region import CameraRegionDialog
        from rehand.hand.gesture_space import spatial_hand
        bounds = ScreenRect(0, 0, 1920, 1080)
        with tempfile.TemporaryDirectory() as folder:
            service = ApplicationService(bounds, VirtualMouse(bounds), store=SettingsStore(Path(folder)/'settings.json'))
            service._frame = service._full_frame = np.zeros((240, 320, 3), np.uint8)
            settings_dialog = CameraPage(service)
            region_dialog = CameraRegionDialog(service)
            try:
                settings_dialog.zoom_field.slider.setValue(150)
                service.set_settings(**settings_dialog.draft.changes())
                region_dialog.editor.region = (.2, .1, .9, .8)
                if region_dialog.editor.image.isNull():
                    raise RuntimeError('Полный кадр не показан в редакторе')
                region_dialog.apply()
                if service.settings.phone_zoom != 1.5 or service.settings.phone_front_region != (.2, .1, .9, .8):
                    raise RuntimeError('Настройки кадра не применились')
                if region_dialog.grab().isNull():
                    raise RuntimeError('Область кадра не отрисовалась')
                if spatial_hand(None) is not None:
                    raise RuntimeError('Ошибка пространственной геометрии')
            finally:
                settings_dialog.close()
                region_dialog.close()
                service.close()
                service._settings_writer.shutdown(wait=True)
    if os.environ.get('REHAND_USABILITY_SMOKE') == '1':
        import tempfile
        from pathlib import Path
        from PySide6.QtTest import QTest
        from PySide6.QtCore import Qt
        from rehand.application import ApplicationService
        from rehand.camera.models import CameraDevice
        from rehand.presentation import Snapshot
        from rehand.settings import SettingsStore
        from rehand.sources import SourceManager
        from rehand.ui.main_window import MainWindow
        from rehand.virtual_mouse import VirtualMouse
        bounds = ScreenRect(0, 0, 1920, 1080)
        with tempfile.TemporaryDirectory() as folder:
            sources = SourceManager()
            sources.devices = (CameraDevice('smoke:usb', 0, 1400, 'USB Camera'),)
            sources.refresh = lambda: sources.devices
            sources.phone_devices = lambda: ()
            service = ApplicationService(bounds, VirtualMouse(bounds), sources=sources,
                                         store=SettingsStore(Path(folder)/'settings.json'))
            service.snapshot = Snapshot(ready=True, frame=np.zeros((240, 320, 3), np.uint8), frame_sequence=1)
            connections = []
            service.connect_source = lambda **options: connections.append(options)
            window = MainWindow(service, register_hotkey=False)
            try:
                window.show()
                for width, height in ((1180, 820), (900, 640)):
                    window.resize(width, height)
                    window.refresh_state()
                    application.processEvents()
                    if window.grab().isNull() or not window.camera_page.device_picker.isVisible():
                        raise RuntimeError('Главный экран не отрисовался')
                window.show_settings()
                application.processEvents()
                if not window.camera_page.resolution.isVisible():
                    raise RuntimeError('Настройки не открылись поверх главного экрана')
                window.settings_dialog.close()
                page = window.camera_page
                page.device_picker.setCurrentIndex(1)
                page.zoom_field.slider.setValue(150)
                if service.settings.source != 'camera' or connections:
                    raise RuntimeError('Черновик камеры применился преждевременно')
                page.cancel_draft()
                if page.draft.dirty or page.draft.value.source != 'camera':
                    raise RuntimeError('Черновик камеры не отменился')
                page.device_picker.setCurrentIndex(1)
                page.zoom_field.slider.setValue(150)
                page.apply_camera()
                if len(connections) != 1 or service.settings.source != 'scrcpy' or service.settings.phone_zoom != 1.5:
                    raise RuntimeError('Параметры камеры не применились одной операцией')
                item = window.help_button
                QTest.mouseMove(window, window.rect().bottomLeft())
                application.processEvents()
                def pixel():
                    picture = item.grab().toImage()
                    return picture.pixelColor(round(picture.width()*.25), round(picture.height()*.5)).rgba()
                normal = pixel()
                QTest.mouseMove(item, item.rect().center())
                application.processEvents()
                if pixel() == normal:
                    raise RuntimeError('Кнопка не реагирует на наведение')
            finally:
                window.close()
                service.wait_closed(5)
                service._settings_writer.shutdown(wait=True)
            if service.store.load() != service.settings:
                raise RuntimeError('Настройки нового интерфейса не сохранились')
    if os.environ.get('REHAND_PINCH_SMOKE') == '1':
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from rehand.hand.pinch_model import FEATURE_COUNT, ProfileStore, train_repetitions
        from rehand.hand.pinch_calibration import CalibrationStatus
        from rehand.presentation import Snapshot
        from rehand.settings import Settings
        from rehand.ui.pinch_setup import PinchSetupDialog
        opened = [[0.0]*FEATURE_COUNT for _ in range(30)]
        closed = [[1.0]*FEATURE_COUNT for _ in range(30)]
        trained = train_repetitions([opened,closed,opened,closed])
        if trained.model is None:
            raise RuntimeError('Локальный распознаватель щипка не обучается')
        with tempfile.TemporaryDirectory() as folder:
            profiles = ProfileStore(Path(folder)/'pinch_profiles.json')
            profiles.models['smoke:camera'] = trained.model
            profiles.save()
            if ProfileStore(profiles.path).models.get('smoke:camera') != trained.model:
                raise RuntimeError('Настройка щипка не сохранилась')
        state = Snapshot(ready=True,frame=np.zeros((240,320,3),np.uint8),frame_sequence=1)
        service = SimpleNamespace(settings=Settings(),latest=lambda:state,
            pinch_setup_status=lambda:CalibrationStatus(step=4,can_apply=True),
            capture_pinch_example=lambda:None,end_pinch_setup=lambda **options:None)
        dialog = PinchSetupDialog(service)
        try:
            dialog.show()
            application.processEvents()
            if dialog.grab().isNull() or not dialog.save_button.isEnabled():
                raise RuntimeError('Настройка щипка не отрисовалась')
        finally:
            dialog.close()
    if os.environ.get('REHAND_PHONE_RUNTIME_SMOKE') == '1':
        import sys
        import subprocess
        from pathlib import Path
        from rehand.camera.scrcpy import find_scrcpy_executable, find_adb_executable
        expected_root = Path(sys._MEIPASS)/'runtime/scrcpy'
        for program, arguments in ((find_scrcpy_executable(), ['--version']),
                                   (find_adb_executable(), ['version'])):
            if program is None or Path(program).parent != expected_root:
                raise RuntimeError('Телефон использует внешний комплект вместо встроенного')
            subprocess.check_output([program, *arguments], stderr=subprocess.STDOUT,
                                    timeout=5, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if os.environ.get('REHAND_CONTROL_AREA_SMOKE') == '1':
        import tempfile
        from pathlib import Path
        from rehand.application import ApplicationService
        from rehand.settings import SettingsStore
        from rehand.ui.control_area import ControlAreaDialog
        from rehand.virtual_mouse import VirtualMouse
        bounds = ScreenRect(0, 0, 1920, 1080)
        with tempfile.TemporaryDirectory() as directory:
            service = ApplicationService(bounds, VirtualMouse(bounds),
                                         store=SettingsStore(Path(directory)/'settings.json'))
            dialog = ControlAreaDialog(service)
            try:
                dialog.fields['left'].setValue(15)
                dialog.fields['right'].setValue(20)
                if service.settings.control_area != 'compact':
                    raise RuntimeError('Черновик рамки применился преждевременно')
                dialog.apply()
                if service.settings.control_area != 'custom' or service.settings.custom_area[:2] != (.2,.85):
                    raise RuntimeError('Настраиваемая рамка не применилась')
                service.close()
                service._settings_writer.shutdown(wait=True)
                if service.store.load() != service.settings:
                    raise RuntimeError('Рамка не сохранилась')
            finally:
                dialog.close()
                service.close()
                service._settings_writer.shutdown(wait=True)
    if os.environ.get('REHAND_CAMERA_MODE_SMOKE') == '1':
        import cv2
        from dataclasses import replace
        from pathlib import Path
        from rehand.camera.priority import WindowsCameraControl
        from rehand.settings import SettingsStore
        from rehand.sources import SourceManager
        settings = replace(SettingsStore().load(), source='camera', camera_mode='smooth_bright')
        source = SourceManager().candidates(settings)[0]
        source.profile_path = Path(result).with_name('packaged-camera-profile.json')
        path = next(item.path for item in source.device_sources if item.backend == cv2.CAP_MSMF)
        with WindowsCameraControl(path) as control:
            original = control.read()
        try:
            status = source.open()
            if not status.ready or source._priority_lease is None:
                raise RuntimeError('Режим камеры не запустился')
            with WindowsCameraControl(path) as control:
                if control.read() != 0:
                    raise RuntimeError('Приоритет плавности не установлен')
            if source.read_latest(timeout=1) is None:
                raise RuntimeError('Камера не вернула кадр')
        finally:
            source.close()
        with WindowsCameraControl(path) as control:
            if control.read() != original:
                raise RuntimeError('Исходный режим камеры не восстановлен')
    if result:
        from pathlib import Path
        checks = ['hand model VIDEO and IMAGE', 'Qt cursor widget', 'H.264 decoder']
        checks.extend(name for flag, name in (
            ('REHAND_FRAMING_SMOKE', 'camera framing'),
            ('REHAND_USABILITY_SMOKE', 'single screen, settings overlay, camera draft, hover and settings persistence'),
            ('REHAND_PHONE_RUNTIME_SMOKE', 'bundled scrcpy and ADB'),
            ('REHAND_PINCH_SMOKE', 'pinch training, profile persistence and setup overlay'),
            ('REHAND_VISIBLE_CONTACT_SMOKE', 'visible contact and opening despite disagreeing depth'),
            ('REHAND_ADDON_SMOKE', 'optional RTMPose CPU, addon worker and switches'),
        ) if os.environ.get(flag) == '1')
        Path(result).write_text(', '.join(checks)+': OK', encoding='utf-8')
    return 0


if __name__ == '__main__':
    if os.environ.get('REHAND_PACKAGED_SMOKE') == '1':
        try:
            smoke_exit = packaged_smoke()
        except Exception:
            import traceback
            from pathlib import Path
            result_path = os.environ.get('REHAND_SMOKE_RESULT')
            if result_path:
                Path(result_path).write_text(traceback.format_exc(), encoding='utf-8')
            smoke_exit = 1
        raise SystemExit(smoke_exit)
    from rehand.app import run
    raise SystemExit(run())
