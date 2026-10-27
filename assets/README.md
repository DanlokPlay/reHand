# Ресурсы текущих приложений

`hand_landmarker.task` — MediaPipe Hand Landmarker, включается в оба EXE.
В MediaPipe он выдаёт скелет; в HaMeR находит область кисти.

`scrcpy/` — официальный Windows x64 runtime scrcpy 4.1 с ADB и библиотеками.
При сборке включается в `runtime/scrcpy/`. Источник и контрольные суммы файлов:
`scrcpy/manifest.json`; уведомления и лицензии находятся рядом с комплектом.

Веса и MANO HaMeR лежат во внешней среде; пути задаёт JSON-конфиг.
Прежний RTMPose ONNX перенесён в локальный архив вместе с опытами и не нужен
для сборки текущих программ или редактора данных. Источник и SHA сохранены
в [исторических метаданных](../docs/history/assets/rtmpose_hand5.json).

[Сторонние компоненты](../THIRD_PARTY_NOTICES.md).
