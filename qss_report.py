"""Day 16. The same report for both platforms: every query in report_qss.sql, written into platform-report.md."""
from pathlib import Path

from d16_report import END, START, tables

if __name__ == "__main__":
    f = Path("platform-report.md")
    text = f.read_text(encoding="utf-8")
    numbers = "\n\n".join(tables(Path("report_qss.sql").read_text(encoding="utf-8")))
    f.write_text(text[: text.index(START)] + START + "\n" + numbers + "\n" + text[text.index(END):], encoding="utf-8")
    print(numbers)
