# Сторонние компоненты

Этот документ перечисляет источники ресурсов и библиотек reHand.
Лицензии сторонних компонентов не задают автоматически лицензию
собственного кода приложения.

## Модели

| Компонент | Применение | Источник |
|---|---|---|
| MediaPipe Hand Landmarker | Ладонь, точки кисти и курсор | [Официальное описание](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) |
| RTMPose-m Hand5 256×256 | Необязательное уточнение точек пальцев | [Проект MMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose#hand-2d-21-keypoints) |

RTMPose взят из официального архива OpenMMLab. Его URL и SHA-256 записаны
в [assets/rtmpose_hand5.json](assets/rtmpose_hand5.json).
[Лицензия исходного кода MMPose](https://github.com/open-mmlab/mmpose/blob/main/LICENSE)
опубликована отдельно от происхождения весов и обучающих данных;
описание checkpoint следует проверять по материалам авторов модели.

## Исполнение и интерфейс

- **ONNX Runtime** — исполнение RTMPose на CPU. [Лицензия MIT](https://github.com/microsoft/onnxruntime/blob/main/LICENSE).
  Его `LICENSE` и `ThirdPartyNotices.txt` включаются в EXE при сборке.
- **MediaPipe, NumPy, OpenCV, PySide6/Qt, PyAV, pywin32, screeninfo,
  cv2-enumerate-cameras** — Python-зависимости с собственными лицензиями.
  Версии закреплены в [req.txt](req.txt); тексты лицензий поставляются
  в соответствующих дистрибутивах пакетов.
- **PyInstaller и pytest** — инструменты сборки и проверки;
  версии находятся в [requirements-dev.txt](requirements-dev.txt).

## Телефонный комплект

В `assets/scrcpy/` находится официальный Windows x64 runtime scrcpy 4.1
с ADB и необходимыми библиотеками. Источник архива и контрольные суммы
каждого файла записаны в [manifest.json](assets/scrcpy/manifest.json).

- [scrcpy LICENSE](assets/scrcpy/LICENSE.txt).
- [Уведомления о зависимостях комплекта](assets/scrcpy/NOTICE.txt).

Файлы телефонного комплекта включаются в EXE без удаления уведомлений.
Модели, DLL и исполняемые файлы в `assets/` нужны для сборки и запуска;
это не временные артефакты проекта.
