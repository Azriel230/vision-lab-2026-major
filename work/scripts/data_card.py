"""Паспорт M0 по сохранённому manifest. Файлы фотографий и веса не нужны."""
import csv
from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

from work.scripts.review import WORK, verify


def render(work=WORK):
    reports = work / "reports"
    # Копия шаблона хранится в Git, каталог course доступен только локально.
    template = (reports / "M0_TEMPLATE.md").read_text(encoding="utf-8-sig")
    original = work.parent / "course/templates/DATA_CARD.md"
    if original.exists() and original.read_text(encoding="utf-8-sig").strip() != template.strip():
        raise ValueError("M0_TEMPLATE.md differs from course/templates/DATA_CARD.md")
    dates = json.loads((reports / "M0_DATES.json").read_text(encoding="utf-8-sig"))

    def when(key, fallback):
        value = dates[key]
        return date.fromisoformat(value).isoformat() if value else fallback

    manifest = work / "manifests/manifest.csv"
    meta = json.loads(manifest.with_suffix(".json").read_text(encoding="utf8"))
    digest = sha256(manifest.read_bytes()).hexdigest()
    if meta["manifest_sha256"] != digest:
        raise ValueError("Manifest SHA-256 mismatch")
    with manifest.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    mapping = sorted({(int(r["class_id"]), r["class_name"]) for r in rows})
    classes = ", ".join(f"`{name}` → {i}" for i, name in mapping)
    counts = Counter(r["split"] for r in rows)
    splits = ("train", "validation", "test")
    sizes = " / ".join(str(counts[s]) for s in splits)
    sources = " / ".join(str(len({r["source_id"] for r in rows if r["split"] == s}))
                         for s in splits)
    excluded = ", ".join(f"`{i}`" for i in meta["excluded"]) or "нет"
    received = when("received", "не указана")
    frozen = when("protocol_frozen", "дата не указана")
    first = when("first_test_evaluation", "в M0 не выполнялась")
    values = [
        "[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), Parkhi et al. "
        "(2012). [Условия CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).",
        "Официальные списки trainval.txt и test.txt, версия выборки зафиксирована "
        f"хешем manifest.csv. Дата получения данных — {received}.",
        classes + ".",
        f"{meta['mode']}, seed {meta['seed']}. Фотографий — {sizes}, всего {len(rows)}.",
        f"SHA-256 файла manifest.csv — `{digest}`.",
        "Точные дубликаты проверены по SHA-256. Для поиска близких снимков применены "
        f"dHash и визуальная проверка по журналу AUDIT.md. Исключённые ID — {excluded}. "
        "Добор выполнен из тех же официальных списков до заданных размеров.",
        "Идентификатор исходного снимка или группы связанных кадров. "
        f"Уникальных источников в train/validation/test — {sources}. "
        "Группы между частями не пересекаются. Возможны нераспознанные серии и повторные фотографии одной особи.",
        "RGB 64×64, билинейная интерполяция, float32 в [0, 1]. Для логистической регрессии "
        "RGB 16×16 из оригинала, StandardScaler обучен только на train. Маска trimap "
        "1 → 1, 2 → 0, 3 → 255 (игнорировать), ближайший сосед, int64.",
        "M0 оценивает исходные validation-фото без искажений. План §3.2 для атласа — "
        "сдвиг вправо 5% и 10%, поворот +10° и +20°, яркость ×0,7 и ×1,3, "
        "размытие σ = 0,5 и 1,0 при 64×64 с масштабом min(H,W)/64, шум σ = 0,03 и 0,08. "
        "При потере более 10% площади объекта исключить пример из основной геометрической оценки, "
        "отдельно показать полный набор и долю исключений. Сравнивать на одинаковых ID.",
        f"Фиксация протокола M9 — {frozen}. Первая оценка на test — {first}. "
        "При подготовке M0 проверялись файлы и миниатюры test только для контроля данных.",
        "В M0 предобученные веса не использовались. Для будущих моделей с внешними весами "
        "возможны пересечения данных предобучения с Pet.",
        "Распознавание произвольных пород и объектов за пределами четырёх классов. "
        "Перенос на новых животных и другие условия съёмки не проверен.",
    ]
    lines = template.splitlines()
    fields = [i for i, line in enumerate(lines) if line.startswith("- ")]
    for i, value in zip(fields, values, strict=True):
        lines[i] += " " + value
    return "\n".join(lines) + "\n"


def write_card(work=WORK):
    verify(lambda name: (work / name).read_bytes())
    content = render(work)
    path = work / "reports/M0_DATA_CARD.md"
    if path.exists() and path.read_text(encoding="utf8") != content:
        backup = work / "cache/m0-cards"
        backup.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        (backup / (sha256(data).hexdigest() + ".md")).write_bytes(data)
    path.write_text(content, encoding="utf8", newline="\n")
    return path
