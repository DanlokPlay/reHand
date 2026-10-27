# Сторонние компоненты

Этот документ перечисляет источники ресурсов и библиотек reHand.
Лицензии сторонних компонентов не задают автоматически лицензию
собственного кода приложения.

## Модели

| Компонент | Применение | Источник |
|---|---|---|
| MediaPipe Hand Landmarker | Ладонь, точки кисти и курсор | [Официальное описание](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) |
| RTMPose-m Hand5 256×256 | Прежние исследования, веса перенесены в локальный архив | [Проект MMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose#hand-2d-21-keypoints) |
| HaMeR | Отдельная пробная сборка: внешний CUDA worker, исходники и веса; основной MediaPipe EXE не изменён | [Код и MIT LICENSE](https://github.com/geopavlakos/hamer/blob/main/LICENSE.md), [checkpoint автора](https://huggingface.co/spaces/geopavlakos/HaMeR) |
| Hamba | Исходники проверены вне приложения; полный checkpoint пока не загружен | [Проект и CC BY-NC 4.0](https://github.com/humansensinglab/Hamba) |
| HaMeR–AnyHand | Отдельные исследовательские прогоны; в приложение и EXE не включён | [Код AnyHand](https://github.com/chen-si-cs/AnyHand), [веса и CC BY-NC-ND 4.0](https://huggingface.co/chen-si-02/AnyHand-Models) |
| OmniHands Image / Video | Отдельная проверка официальных checkpoint вне приложения и EXE | [Официальный репозиторий](https://github.com/LinDixuan/OmniHands), [страница проекта](https://omnihand.github.io/) |

RTMPose взят из официального архива OpenMMLab. Его URL и SHA-256 записаны
в [сохранённых метаданных](docs/history/assets/rtmpose_hand5.json).
[Лицензия исходного кода MMPose](https://github.com/open-mmlab/mmpose/blob/main/LICENSE)
опубликована отдельно от происхождения весов и обучающих данных;
описание checkpoint следует проверять по материалам авторов модели.

MANO используется только в отдельном исследовательском окружении по уже
имеющемуся локальному ресурсу; его файлы не включены в Git или чистый EXE.
У [MANO](https://mano.is.tue.mpg.de/) свои условия доступа и использования,
которые не заменяются лицензией исходного кода HaMeR. Материалы MaskHand
изучены по публикации; работоспособный комплект кода модели и весов не найден.

## Исполнение и интерфейс

- **ONNX Runtime** — использовался в прежних исследовательских инструментах,
  текущие программы и редактор данных его не требуют. [Лицензия MIT](https://github.com/microsoft/onnxruntime/blob/main/LICENSE).
- **MediaPipe, NumPy, OpenCV, PySide6/Qt, PyAV, pywin32, screeninfo,
  cv2-enumerate-cameras** — Python-зависимости с собственными лицензиями.
  Версии закреплены в [req.txt](req.txt); тексты лицензий поставляются
  в соответствующих дистрибутивах пакетов.
- **PyInstaller, pytest и psutil** — инструменты сборки, проверки и измерений;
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
