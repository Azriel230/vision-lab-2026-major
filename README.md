# Vision Lab · M0

Воспроизводимый эксперимент по классификации четырёх пород Oxford-IIIT Pet. Исходные материалы и условия [практикума](https://github.com/rgordeev/vision-lab/tree/43a7f14c46349d4551a788f627e3015b75c5d34e). Python 3.12, CPU. Рабочий каталог — корень проекта.

## Подготовка и полный запуск

| Этап | Linux | Windows PowerShell |
|---|---|---|
| Установка и тесты | `python3.12 setup_m0.py` | `py -3.12 setup_m0.py` |
| Проверка дубликатов | `.venv/bin/python -m work.scripts.m0 audit` | `.\.venv\Scripts\python.exe -m work.scripts.m0 audit` |
| Пересчёт M0 | `.venv/bin/python -m work.scripts.m0 run` | `.\.venv\Scripts\python.exe -m work.scripts.m0 run` |

Первый запуск требует сети для получения [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/). Протокол compact и исключения заданы в [конфигурации](work/configs/m0.json) и [журнале](work/reports/AUDIT.md). Оценка проводится на validation. Для просмотра результатов выполните [ноутбук](work/notebooks/M0.ipynb) в среде .venv.

## Быстрая проверка без обучения

При наличии архива результатов выполните `python -m work.scripts.review work/M0_review.zip` или укажите путь к полученному архиву. Достаточно стандартной библиотеки. Если сохранены распакованные результаты, выполните `python -m work.scripts.m0 pack` для сборки архива. Сверяйте SHA-256 manifest и предсказания по ID. Отличия версий и времени выполнения допустимы.

## M1 · Свёртка и устойчивость к горизонтальному сдвигу

Из корня в активированной среде Python 3.12. Требуются данные, manifest и результаты M0. Если они ещё не подготовлены, сначала выполните M0. Для проверки готового M1 достаточно сохранённых таблиц, плана и manifest.

```bash
python -m unittest work.tests.test_m1 -v
python -m work.scripts.m1 plan
python -m work.scripts.m1 run
python -m work.scripts.m1 verify
python -m work.scripts.m1 pack
```

Перед plan проверьте прогноз в [конфигурации](work/configs/m1.json). Команда фиксирует параметры и прогноз до измерения. Завершённый опыт защищён от перезаписи. Опция run --device cpu или run --device cuda выбирает устройство. По умолчанию используется CUDA при наличии, иначе CPU. Для повтора с нуля сохраните старую версию проекта и используйте отдельную копию без work/results/m1, work/checkpoints/m1 и двух сгенерированных карточек M1.

[Ноутбук M1](work/notebooks/M1.ipynb) читает локальные результаты. Для комплекта с reference при отсутствии локального запуска он показывает помеченный контрольный пример. Для воспроизведения метрик из архива запустите `python -m work.scripts.m1 review --archive work/M1_review.zip`. Пообъектные ответы, кривые, параметры, тайминги и SHA-256 весов лежат в work/results/m1. Файлы initial.pt, cnn-plain.pt и cnn-shift.pt находятся в work/checkpoints/m1. Для передачи весов используйте отдельный архив. Контрольные суммы зависят от среды, численные расхождения и изменения предсказаний нужно документировать.

## M2 · Ручные признаки

Для [M2](work/notebooks/M2.ipynb) нужны исходные данные и завершённый M0 в work. Обучение M1 и GPU не требуются. Из корня проекта в активной .venv выполните

```bash
python -m unittest work.tests.test_m2 -v
python -m work.scripts.m2 plan
python -m work.scripts.m2 run
python -m work.scripts.m2 verify
python -m work.scripts.m2 pack
python -m work.scripts.m2 review --archive work/M2_review.zip
```

До plan прочитайте прогноз в work/configs/m2.json. Команда фиксирует конфигурацию и manifest. Сохраните исходный каталог для истории, повторяйте опыт в новой копии с M0. После run выберите ядро .venv, выполните все ячейки отчёта и сохраните его. Проверьте происхождение измерений в первой ячейке. В комплекте с reference команда `python -m work.scripts.m2 reference` проверяет контрольный пример. Для проверки архива результатов или примера достаточно Python без ML-пакетов. Веса остаются в work/checkpoints/m2 и для пересчёта метрик не требуются.

## M3 · SIFT и восстановление геометрии

После M0 в активной .venv из корня выполните

```bash
python -m unittest work.tests.test_m3 -v
python -m work.scripts.m3 plan
python -m work.scripts.m3 run
python -m work.scripts.m3 verify
python -m work.scripts.m3 pack
python -m work.scripts.m3 review --archive work/M3_review.zip
```

Проверьте прогноз в work/configs/m3.json до plan. Для запуска нужны manifest, результаты M0 и исходные фотографии. M1, M2 и GPU не требуются. Запуск фиксирует выбор порога до validation. Для нового опыта сохраните старый проект и используйте свежую копию с M0. Выполните все ячейки [отчёта](work/notebooks/M3.ipynb) и сохраните результаты. В комплекте с reference встроенный пример проверяется командой `python -m work.scripts.m3 reference`. Команды review и reference обходятся стандартной библиотекой Python 3.12.

## M4 · Контрастивное обучение и поиск

Нужны готовые M0 и M1, включая work/checkpoints/m1/initial.pt и cnn-plain.pt, сохранённый порядок train и исходные фотографии. Если данных ещё нет, выполните M0 и M1 по инструкциям выше. M2 и M3 пересчитывать не требуется. В активированной среде Python 3.12 из корня выполните

```bash
python -m pip install -r work/requirements-m4.txt
python -m unittest work.tests.test_m4 -v
python -m work.scripts.m4 plan
python -m work.scripts.m4 run
python -m work.scripts.m4 verify
python -m work.scripts.m4 pack
python -m work.scripts.m4 review --archive work/M4_review.zip
```

До plan согласуйте прогноз и параметры в work/configs/m4.json. Первый run загружает frozen openai/clip-vit-base-patch32 с Hugging Face. Доступны --device cpu, --device cuda, --clip-dir с локальной папкой оригинальной модели в формате pytorch_model.bin. По умолчанию используется CUDA, если она доступна. Признаки CLIP кэшируются в work/cache/m4. Для нового запуска сохраните предыдущий результат в отдельном проекте. Исправив сбой загрузки до окончания эксперимента, повторите run с прежним планом.

Выполните и сохраните [ноутбук M4](work/notebooks/M4.ipynb). Для проверки результатов хватает Python и NumPy. Команда `python -m work.scripts.m4 reference` проверяет поставляемый пример. Архив проверки включает массивы и таблицы, обученные веса и пробы хранятся отдельно в work/checkpoints/m4. Сценарий ограничен validation, test остаётся закрытым до финального протокола.

## M5 · Сегментация и локализация

Из корня в среде M0 с совместимыми torch и torchvision. Нужны завершённый M0, исходные фото и trimap. Модели M1–M4 не нужны. До plan согласуйте прогноз в work/configs/m5.json.

```bash
python -m unittest work.tests.test_m5 -v
python -m work.scripts.m5 plan
python -m work.scripts.m5 run
python -m work.scripts.m5 verify
python -m work.scripts.m5 pack
python -m work.scripts.m5 review --archive work/M5_review.zip
```

Первый запуск загружает официальные веса сегментации torchvision. Для run доступны --device cpu и --device cuda, автоматически выбирается CUDA при наличии. Сохраните предыдущий опыт отдельно перед повторением. Завершив расчёт, выполните все ячейки [отчёта](work/notebooks/M5.ipynb) и сохраните его. Для проверки встроенного примера в комплекте выполните `python -m work.scripts.m5 reference`. Для reference и review достаточно Python 3.12 и NumPy. Массив masks.npz хранит GT, бинарные маски и вероятности на предсказанном foreground для проверки результатов без весов.

## M6 · Позиции и self-attention

Эксперимент использует CPU, NumPy и Matplotlib. Тест сверки использует PyTorch из окружения M0. Данные и веса генерируются локально. До первого запуска проверьте прогноз в work/configs/m6.json. Из корня проекта выполните

```bash
python -m unittest work.tests.test_m6 -v
python -m work.scripts.m6 plan
python -m work.scripts.m6 run
python -m work.scripts.m6 verify
python -m work.scripts.m6 pack
python -m work.scripts.m6 review --archive work/M6_review.zip
```

Перезапустите ядро и выполните все ячейки [отчёта](work/notebooks/M6.ipynb), сохраните вывод. Для сверки комплектного примера без собственного запуска доступна команда `python -m work.scripts.m6 reference`. Для пересчёта из inputs.npz достаточно NumPy. Повторный опыт выполняйте в отдельной копии проекта.

## M7 · PCA, VAE и GAN

Для обучения нужны выполненный M0 compact, фотографии Pet в work/data/oxford-iiit-pet, NumPy, Pillow, scikit-learn, Matplotlib и PyTorch. Запуск на CPU из корня проекта. Проверьте прогноз в work/configs/m7.json до plan.

```bash
python -m unittest work.tests.test_m7 -v
python -m work.scripts.m7 plan
python -m work.scripts.m7 run
python -m work.scripts.m7 verify
python -m work.scripts.m7 pack
python -m work.scripts.m7 review --archive work/M7_review.zip
```

Перезапустите ядро и выполните [отчёт](work/notebooks/M7.ipynb) целиком, сохраните результаты. Для проверки комплектного запуска без исходных фотографий используйте `python -m work.scripts.m7 reference`. Для новой серии используйте чистую копию с M0. Параметры сетей сохраняются локально в work/checkpoints/m7. Пересчёт метрик использует только сохранённые массивы без загрузки весов.

## M8 · DDPM и спектральный контроль

Для обучения нужны M0 compact, фотографии Pet в work/data/oxford-iiit-pet, NumPy, SciPy, Pillow, Matplotlib и PyTorch. Для сравнения используется завершённый локальный M7 либо reference/m7 из комплекта. Проверьте прогноз в work/configs/m8.json до планирования. Из корня проекта в среде M0 выполните

```bash
python -m unittest work.tests.test_m8 -v
python -m work.scripts.m8 plan
python -m work.scripts.m8 run
python -m work.scripts.m8 verify
python -m work.scripts.m8 pack
python -m work.scripts.m8 review --archive work/M8_review.zip
```

Перезапустите ядро, выполните [отчёт](work/notebooks/M8.ipynb) и сохраните вывод. Для проверки комплектного опыта без обучения выполните `python -m work.scripts.m8 reference`. Для пересчёта по arrays.npz нужны NumPy и SciPy. В файле сохранены веса, траектории и исходные миниатюры. Повторную серию начинайте в отдельной копии с M0.
