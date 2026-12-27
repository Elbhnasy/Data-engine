"""Day 16. The same report for both platforms: every query in reports/report_qss.sql, written into reports/platform-report.md."""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roadmap.d16_report import END, START, tables

if __name__ == "__main__":
    f = Path("reports/platform-report.md")
    text = f.read_text(encoding="utf-8")
    numbers = "\n\n".join(tables(Path("reports/report_qss.sql").read_text(encoding="utf-8")))
    f.write_text(text[: text.index(START)] + START + "\n" + numbers + "\n" + text[text.index(END):], encoding="utf-8")
    print(numbers)
