# Разработка и сборка

Один репозиторий, общий конвейер и два распознавателя. Windows x64, основной
интерфейс и тесты — Python 3.12; внешний HaMeR-worker — отдельная Python 3.9 CUDA-среда.

## Среда

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe main.py
```

`req.txt` — зависимости обоих интерфейсов. `requirements-dev.txt` добавляет pytest,
PyInstaller и psutil для измерений; Torch сюда не входит.
Редактор данных использует MediaPipe-подсказки и не требует старого RTMPose.

## Структура

```text
main.py / hamer_trial.py    два запуска одного проекта
rehand/application.py       камеры, настройки, сессия и жизненный цикл
rehand/hand/                MediaPipe и общая логика жестов/курсора/ввода
rehand/camera/, rehand/ui/   общий захват и Qt
rehand/evaluation/          метрики и ресурсы для сравнения
rehand/training/            поддержка записи и ручной разметки, вне EXE
research/                  запуск и подготовка данных
configs/                   примеры конфигурации без личных данных
tools/hamer_*.py            адаптер, IPC и внешний CUDA-worker
tools/hamer_model_loader.py строгая загрузка только HaMeR
tools/benchmark_models.py   единый стенд сравнения
tools/summarize_benchmarks.py отчёт, таблицы и локальные наложения
tests/                     проверки без камеры и системной мыши
docs/history/              история прежних опытов
```

[Устройство и поток данных](architecture.md). Сборки, окружения, веса и личные
данные исключены из Git. Исторические команды следует читать с учётом даты.

## MediaPipe

```powershell
py -3.12 main.py
py -3.12 -m PyInstaller --noconfirm --clean --distpath dist-clean --workpath build/clean-baseline reHand.spec
py -3.12 tools/verify_release.py
py -3.12 tools/verify_package.py
```

Сборка содержит MediaPipe и scrcpy/ADB. Torch, ONNX и инструменты данных
не включаются. `verify_release.py` сравнивает исходники с байткодом пакета,
проверяет ресурсы и отсутствие снятых надстроек.

## HaMeR

Сначала подготовьте внешние компоненты по [инструкции HaMeR](hamer-trial.md).
Локальный конфиг: `artifacts/recorded-video-preparation/hamer-trial-runtime.json`;
его шаблон — `configs/hamer-trial.example.json`.

```powershell
py -3.12 hamer_trial.py --no-input
py -3.12 tools/build_hamer_trial.py --incremental
py -3.12 tools/verify_hamer_trial.py
```

Для проверки готового EXE без камеры/системной мыши:

```powershell
.\dist-hamer\reHand-HaMeR.exe --self-check --result D:/_reHand/artifacts/hamer-check.json
```

Вся папка `dist-hamer` нужна для запуска: UI-EXE, JSON-конфиг и worker-файлы.
Пути внешней среды, HaMeR и MANO берутся из JSON. Проверка использует сохранённый
контрольный кадр из `self_check_sample`; на другой машине задайте свой файл.

## Тесты и сравнение

```powershell
py -3.12 -m pytest -q
py -3.12 tools/render_preview.py
```

Unit-тесты подтверждают свежесть/отмену результатов, жесты, отпускание кнопки,
камеры, UI, IPC и корректность знаменателей метрик. Они не подтверждают
точность нейросети на реальных пальцах. Для реальных данных используйте
[единый протокол сравнения](comparison.md). Во время замеров не запускайте
сборку EXE или другие модельные тесты.

## Данные

`research/record_training_video.bat` — запись с живыми MP-точками;
`research/record_training_data.bat` — редактор;
`research/review_prepared_frames.bat` — проверка подготовленной серии.
[Описание](../research/README.md). Черновики автоматически не становятся эталоном.
