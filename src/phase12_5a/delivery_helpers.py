"""Common report source structures for Markdown and the existing Word builder."""
import os
from pathlib import Path


def table(title, columns, rows):
    return title, columns, [[str(value) for value in row] for row in rows]


def figure(directory, key, title, explanation):
    return str(directory / f"{key}.png"), title, explanation


def make_section(title, paragraphs, tables=(), figures=()):
    return dict(title=title, paragraphs=list(paragraphs), tables=list(tables), figures=list(figures))


def markup(sections, root):
    parts = []
    for section in sections:
        parts.extend(["## " + section["title"], *section["paragraphs"]])
        for title, headings, rows in section["tables"]:
            if rows:
                parts.append("**" + title + "**")
                parts.append("\n".join("| " + " | ".join(row) + " |" for row in (headings, ["---"] * len(headings), *rows)))
        for name, title, description in section["figures"]:
            if Path(name).exists():
                parts.extend([f"![{title}]({Path(os.path.relpath(name, root)).as_posix()})", description])
    return "\n\n".join(parts) + "\n"
