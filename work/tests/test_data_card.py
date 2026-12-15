import unittest
from work.scripts.review import WORK


class TemplateTests(unittest.TestCase):
    def test_template(self):
        source = WORK.parent / "course/templates/DATA_CARD.md"
        local = (WORK / "reports/M0_TEMPLATE.md").read_text(encoding="utf8").strip()
        if source.is_file():
            self.assertEqual(local, source.read_text(encoding="utf-8-sig").strip())
        self.assertEqual(local.splitlines()[0], "# Паспорт данных")
        self.assertEqual(sum(line.startswith("- ") and line.endswith(":")
                             for line in local.splitlines()), 12)
