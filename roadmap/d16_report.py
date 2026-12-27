"""Day 16. Run every query in reports/report.sql and write the numbers into reports/batch-report.md."""
import re
from pathlib import Path

import duckdb


def tables(sql):
    for title, query in re.findall(r"-- name: ([^\n]+)\n(.+?;)", sql, flags=re.DOTALL):
        cur = duckdb.execute(query)
        names = [c[0] for c in cur.description]
        rows = ["| " + " | ".join(names) + " |", "|" + " --- |" * len(names)]
        rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in cur.fetchall()]
        yield f"### {title}\n\n" + "\n".join(rows)


START, END = "<!-- numbers -->", "<!-- /numbers -->"
if __name__ == "__main__":
    f = Path("reports/batch-report.md")
    text = f.read_text(encoding="utf-8")
    numbers = "\n\n".join(tables(Path("reports/report.sql").read_text(encoding="utf-8")))
    f.write_text(text[: text.index(START)] + START + "\n" + numbers + "\n" + text[text.index(END):], encoding="utf-8")
    print(numbers)
