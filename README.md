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
