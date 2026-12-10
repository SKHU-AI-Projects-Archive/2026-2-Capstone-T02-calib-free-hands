"""The record of what was shot: a small JSON file next to the captures, shown as the list on the capture page.

``<output>/captures/history.json`` holds one entry per saved take (newest last): when, which kind of video
(``checkerboard`` / ``calibration`` = hand / ``work``), the folder it is in, the file, and a one-line summary.
The file survives the program, so the list is there again the next time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

KINDS = ("checkerboard", "calibration", "work")
MAX_ENTRIES = 300


@dataclass
class Entry:
    time: str       # ISO, local time, seconds
    kind: str       # one of KINDS
    folder: str     # name of the folder inside captures/ (the work name, or date_time)
    file: str       # absolute path of the video
    summary: str = ""   # "600 frames · 20.0 s · 0 gaps"
    note: str = ""      # e.g. "f = 880.6 px"

    @property
    def stamp(self) -> datetime:
        try:
            return datetime.fromisoformat(self.time)
        except ValueError:
            return datetime.fromtimestamp(0)


class History:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.entries: list[Entry] = []
        self.load()

    def load(self) -> None:
        self.entries = []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, list):
            return
        for item in data:
            try:
                if item["kind"] in KINDS:
                    self.entries.append(Entry(**{k: item[k] for k in ("time", "kind", "folder", "file")},
                                              summary=item.get("summary", ""), note=item.get("note", "")))
            except (KeyError, TypeError):
                continue  # one broken line does not lose the others

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps([asdict(e) for e in self.entries[-MAX_ENTRIES:]], ensure_ascii=False, indent=1),
                           encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass  # a list that cannot be written is only a list: shooting goes on

    def add(self, kind: str, folder: str, file: Path, summary: str = "", note: str = "",
            when: datetime | None = None) -> Entry:
        entry = Entry((when or datetime.now()).isoformat(timespec="seconds"), kind, folder, str(file), summary, note)
        self.entries.append(entry)
        self.save()
        return entry

    def rename_folder(self, old: str, new: str, captures: Path) -> None:
        """The folder ``old`` was renamed to ``new``: the entries point to the new place."""
        old_dir, new_dir = str(Path(captures) / old), str(Path(captures) / new)
        for entry in self.entries:
            if entry.folder == old:
                entry.folder = new
                if entry.file.startswith(old_dir):
                    entry.file = new_dir + entry.file[len(old_dir):]
        self.save()

    def newest_first(self) -> list[Entry]:
        return list(reversed(self.entries))
