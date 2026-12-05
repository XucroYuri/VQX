"""SQLite checkpoints for successful observations."""

import hashlib
import json
import sqlite3
import stat
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from json.encoder import encode_basestring_ascii
from pathlib import Path

from .engine import Result, _decode_json


def _layout(table: str, columns: str, fields: str, markers: str) -> tuple[str, str, str, str]:
    insert = (f"INSERT INTO {table} (batch, asset, {columns}) "
              f"VALUES ({markers}) ON CONFLICT (batch, asset) DO NOTHING")
    return table, columns, fields, insert


DIMENSION_FIELDS = "width INTEGER NOT NULL, height INTEGER NOT NULL"
OBSERVATION_FIELDS = "payload TEXT NOT NULL"
_DIMENSIONS = _layout("dimension_success", "width, height, source_index", DIMENSION_FIELDS, "?, ?, ?, ?, ?")
_OBSERVATIONS = _layout("observation_success", "payload, source_index", OBSERVATION_FIELDS, "?, ?, ?, ?")
_encode_compact = json.JSONEncoder(separators=(",", ":"), allow_nan=False).encode
_scan_text = json.JSONDecoder().raw_decode


def reserved_paths(path: Path) -> set[Path]:
    paths = {path} | {path.with_name(path.name + suffix) for suffix in ("-journal", "-wal", "-shm")}
    for item in paths:
        try:
            metadata = item.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError(f"SQLite state needs a regular file with one link: {item}")
        if item != path and not path.exists():
            raise ValueError(f"SQLite sidecar already exists without a state database: {item}")
    return paths


def _batch_key(entries: Iterable[tuple[str, Path, list[str]]], settings: list | None) -> tuple[str, int]:
    if settings is None:
        from PIL import Image, ImageFile, __version__

        settings = ["dimensions/v1", __version__, Image.MAX_IMAGE_PIXELS, ImageFile.LOAD_TRUNCATED_IMAGES]
    digest = hashlib.sha256(json.dumps(settings).encode("ascii") + b"\n")
    roots: dict[str, str] = {}
    total = 0
    for total, (asset, root, sources) in enumerate(entries, start=1):
        if (original := str(root)) not in roots:
            roots[original] = f",{encode_basestring_ascii(str(root.resolve()))},"
        count = len(sources) if type(sources) is list else -1
        if count == 1:
            name = sources[0]
            names = f"[{encode_basestring_ascii(name) if type(name) is str else _encode_compact(name)}]"
        elif 0 <= count <= 8 and (type(sources[0]) is str and type(sources[1]) is str
                                  if count == 2 else all(type(name) is str for name in sources)):
            names = f"[{','.join(map(encode_basestring_ascii, sources))}]"
        else:
            names = _encode_compact(sources)
        digest.update(f"[{encode_basestring_ascii(asset)}{roots[original]}{names}]\n".encode("ascii"))
    return digest.hexdigest(), total


class Batch:
    def __init__(self, database: sqlite3.Connection, key: str, *, model: bool):
        self.database = database
        self.key = key
        self.table, self.columns, self.value_fields, self._insert = _OBSERVATIONS if model else _DIMENSIONS
        self._committed_schema = False
        self._has_table()

    def _has_table(self) -> bool:
        if self._committed_schema:
            return True
        exists = self.database.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (self.table,),
        ).fetchone() is not None
        # A surrounding transaction can still roll back a visible table.
        self._committed_schema = exists and not self.database.in_transaction
        return exists

    def ensure_schema(self) -> None:
        if self._has_table():
            return
        self.database.execute(f"""CREATE TABLE IF NOT EXISTS {self.table} (
            batch TEXT NOT NULL,
            asset TEXT NOT NULL,
            {self.value_fields},
            source_index INTEGER NOT NULL CHECK (source_index >= 0),
            PRIMARY KEY (batch, asset)
        ) WITHOUT ROWID""")
        self._committed_schema = not self.database.in_transaction

    def _rows(self, columns: str) -> sqlite3.Cursor:
        return self.database.execute(f"SELECT {columns} FROM {self.table} WHERE batch = ?", (self.key,))

    def success_count(self) -> int:
        return self._rows("count(*)").fetchone()[0] if self._has_table() else 0

    def successes(self) -> dict[str, Result]:
        if not self._has_table():
            return {}
        rows = self._rows(f"asset, {self.columns}")
        if self.table == "dimension_success":
            return {asset: (width, height, index) for asset, width, height, index in rows}
        results = {}
        for asset, payload, index in rows:
            try:
                value = (_decode_json(payload, _scan_text) if type(payload) is str and not payload.startswith("\ufeff")
                         else json.loads(payload))
                results[asset] = value, index
                if type(payload) is str or type(payload) is bytes:
                    del payload
            except (TypeError, ValueError, RecursionError) as exc:
                raise sqlite3.DatabaseError(f"invalid saved observation for asset {asset}") from exc
        return results

    def checkpoint(self, asset: str, result: Result) -> None:
        if self.table == "observation_success":
            payload, index = result
            result = _encode_compact(payload), index
        values = (self.key, asset, *result)

        if self._has_table():
            self.database.execute(self._insert, values)
            return
        # A failed first insert must also roll back table creation.
        with self.write_transaction():
            self.ensure_schema()
            self.database.execute(self._insert, values)
        self._committed_schema = True

    @contextmanager
    def write_transaction(self) -> Iterator[None]:
        # A failed BEGIN does not give this context ownership of a transaction.
        self.database.execute("BEGIN IMMEDIATE")
        try:
            yield
            if self.database.in_transaction:
                self.database.execute("COMMIT")
        except BaseException:
            if self.database.in_transaction:
                self.database.execute("ROLLBACK")
            raise


@contextmanager
def _open_database(path: Path, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
    target = path.as_uri() + "?mode=ro" if read_only else path
    try:
        with closing(sqlite3.connect(target, uri=read_only, isolation_level=None, timeout=15)) as database:
            yield database
    except sqlite3.Error as exc:
        if read_only and getattr(exc, "sqlite_errorcode", None) in (
            sqlite3.SQLITE_READONLY_ROLLBACK, sqlite3.SQLITE_READONLY_RECOVERY,
        ):
            raise ValueError(f"SQLite state {path} requires recovery; resume detection before querying") from exc
        raise ValueError(f"SQLite state {path}: {exc}") from exc


@contextmanager
def open_batch(
    path: Path, entries: list[tuple[str, Path, list[str]]], *, settings: list | None = None,
    expected_batch: str | None = None,
) -> Iterator[Batch]:
    key, _ = _batch_key(entries, settings)
    if expected_batch is not None and expected_batch != f"sha256:{key}":
        raise ValueError("The saved manifest or runtime settings differ from this batch ID. Use the original batch or submit again.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with _open_database(path) as database:
        yield Batch(database, key, model=settings is not None)


def read_progress(
    path: Path | None, entries: Iterable[tuple[str, Path, list[str]]], *, settings: list | None = None,
) -> tuple[str, int, int]:
    key, total = _batch_key(entries, settings)
    if path is None or not path.exists():
        return key, total, 0
    with _open_database(path, read_only=True) as database:
        ok = Batch(database, key, model=settings is not None).success_count()
    if ok > total:
        raise ValueError(f"SQLite state {path} has more successes than assets in the batch")
    return key, total, ok
