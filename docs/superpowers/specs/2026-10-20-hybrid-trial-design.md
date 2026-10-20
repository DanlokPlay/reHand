# Отдельный пробный reHand: быстрый курсор и 3D-пальцы

Пользователь одобрил предложенную после анализа связку MediaPipe/WiLoR.
Сохраняем основной EXE, версии 01/02 и исходники 03. Создаём 04-hybrid на
текущей базе MediaPipe с прежним одним экраном и настройками поверх окна.
GPU-окружение, проверенные веса и ускорители читаются из 03 без копирования.
Настройки 04 отдельные, начальное состояние управления — пауза.

Рассмотрены последовательная связка, параллельная связка и ещё одна модель.
Выбрана параллельная: замеры подтвердили быстрый путь MP и отдельный запас
ускорения подготовки 3D. Качество новой модели пока не проверено.

## Компоненты

1. MP обрабатывает последний кадр в ширине 640, выдаёт ладонь для курсора.
2. Область 3D рассчитывается по основанию ладони и суставам пясти, без
   кончиков пальцев; её положение следует перемещению сразу, масштаб и
   поворот получают короткую стабилизацию. Кадр для 3D сохраняет детализацию
   до ширины 1280. Ожидающего очередного кадра не больше одного.
3. GPU-процесс выполняет только 3D по переданному кадру и области, используя
   проверенные исходные веса. Включается экспериментальное точное отражение
   координат интерполяции для float64 OpenCV 4.11 из предыдущего исследования.
4. Стабилизатор работает с локальной формой кисти и длинами костей;
   быстрые движения пальцев получают больший коэффициент обновления.
   Конечный курсор дополнительного сглаживания не получает.
5. Гибридный конвейер отдельно потребляет MP для движения и 3D для жестов.
   Команды хранят время именно 3D-наблюдения. Свежая ладонь не обновляет
   возраст пальцев и не разрешает старые клики/прокрутку.

## Согласованность и отмена

Кадр, область, сторона кисти, идентификатор руки и поколение обработки
передаются вместе. При паузе, смене камеры, тестовом режиме и закрытии
очереди/готовые результаты сбрасываются, результаты прошлого поколения
не допускаются. Другая рука сбрасывает состояние пальцев и захвата.
Краткая потеря пальцев не разжимает удержание; при отсутствии свежих
3D-наблюдений более 250 мс захват освобождается. Потеря всей ладони,
ошибка модели или закрытие также освобождают кнопку. Последний результат
не превращается в новое наблюдение при каждом опросе.

Старые правила коротких/двойных щипков и подтверждения отпускания сохраняются.
Во время уже начатого захвата движение берётся из MP; смещение не накапливается.
Отображаются отдельно частоты ладони/пальцев и возраст данных пальцев.
Статистику приложения проверять отдельно от синтетической производительности.

## Проверка

Проверить очереди, соответствие кадров, отмену запоздалого 3D, независимое
движение при занятой модели, истечение жестов и освобождение кнопки.
Для стабилизатора — уменьшение шума неподвижной формы, постоянство длин,
быстрое раскрытие и сброс при другой руке. Для области — независимость от
сгибания кончиков и следование перемещению. Проверить точный вход 3D и
нормальные/двойные клики, удержание, прокрутку, паузу и старые тесты базы.
После стенда и проверки окна запустить отдельный вариант на паузе для
живого сравнения. Улучшение физического щипка и устранение дрожания не
объявлять до пользовательской проверки.
# Live-test correction, 20 October

The first comparison failed: the user reports no phone connection and a burst
of false clicks with thumb/index directed toward the camera. The app was paused
and the user closed it. This supersedes any readiness claim for physical use.

Within the already authorized isolated trial, repair the phone picker/application
path and validate rear-camera 1280x720/60 end to end. Do not alter versions 01–03
or the main EXE. Direct scrcpy reception already measures 60 FPS on this phone;
the reported UI connection failure still requires investigation.

Gesture authorization must use raw, same-frame pose quality before any bone
filter. Reject degenerate, heavily foreshortened or implausibly jumping poses,
and mismatches between projected WiLoR palm and its same-frame MP palm. Do not
require agreement with MP fingertips, whose occlusion errors motivated this
trial. Use an orientation-independent palm crop. Stabilized bones are display
only and cannot invent finger contact. Require successive measured contact and
opening samples, preserving ordinary double taps without a cooldown. Any loss
of quality cancels a pending click and disarms new clicks until a reliable
opening; held input gets a bounded grace period and unconditional release.

Record bounded numerical diagnostics, not images/video. Reopen the revised
trial with VirtualMouse first; a physical failure is not resolved until tested
by the user. Test foreshortening, malformed/jumping poses, reacquisition while
closed, rapid double taps, drag release, stale timestamps and phone selection.

## Corrections from the next physical comparison

The first action guard conflated the 90 ms command freshness boundary with
loss of a measured cycle. With ~74 ms inference latency and 30 Hz replies it
disarmed normal clicks between replies. Keep the cycle across brief gaps,
while still refusing stale commands; cancel on actual pose-quality failure
or extended tracking loss. Regress with 120 Hz polling, 30 Hz inference and
74 ms delivery delay. Two taps and a held/released drag must work.

The user then confirmed actual release during rotation. A numerical sample
shows projected tip gap about .12–.14 palms while the inferred spatial gap
grows to .29–.34, enough for the .26 drag release boundary. For an existing
down button only, reject a modest depth-only opening while projected gap is
below .20 palms. A visible opening follows the normal release path. A large
depth-only opening (at least .60 palms for .12 s) can still release; total
tracking loss retains the .25 s bound. This is a contact-continuity heuristic,
not recovered ground truth or a new rule for starting clicks.

A held button may resume the same grab after a brief quality gap and two
fresh closed observations, without any additional down/click event. Once the
button has been released, a closed hand cannot start again without opening.
The test window must show current pinch/grab state; old input events belong
in a separate, briefly shown line. Numerical replay and physical comparison
remain distinct evidence.
