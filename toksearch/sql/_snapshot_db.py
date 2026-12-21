# Copyright 2026 General Atomics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The connection half of `toksearch.sql.snapshot`: DuckDB over a resolved
snapshot's Parquet, and the DB-API-shaped objects callers hold.

`toksearch.sql.snapshot` re-exports `connect`, `SnapshotConnection` and
`SnapshotCursor` (and defines `SnapshotNotice`). This module imports from
`snapshot` at import time; `snapshot` reaches back here only lazily, through
its module `__getattr__`, so either module may be imported first.
"""

import os
import re
import ssl
import sys
import threading
import time
import warnings

from .snapshot import (
    COLLATIONS,
    CONDA_PACKAGES,
    SnapshotError,
    SnapshotNotice,
    _pinned,
    _scrub,
    env_var,
    fetch_manifest,
    is_local,
    resolve,
    resolve_base,
    token_for,
)


# -- the connection ------------------------------------------------------------

_noticed = set()


def _import_duckdb():
    try:
        import duckdb
        import sqlglot  # noqa: F401
    except ImportError as exc:
        raise SnapshotError(
            "reading a SQL snapshot needs DuckDB and sqlglot ({}). Install "
            "them: `conda install {}`. A device package that ships a "
            "sql_snapshot locator, such as toksearch_d3d, declares them.".format(
                exc, CONDA_PACKAGES)) from exc
    return duckdb


# Moved to snapshot.token_for (public: a caller of resolve needs it too);
# the old name stays for anything that still imports it from here.
_token_for = token_for


def _open_duckdb(duckdb, token, base=None):
    """An in-memory DuckDB with httpfs loaded (from the conda prefix on Linux).

    Extensions are never fetched from DuckDB's own server: an FDP
    environment gets its binaries from conda-forge. That package installs
    the extension under <prefix>/duckdb/extensions and does not sign it,
    so both the directory and allow_unsigned_extensions are needed. The
    trust is conda-forge's build, the same trust every other package in
    the environment has. The directory is set even when it does not
    exist, so unsigned loading never reaches ~/.duckdb instead.

    macOS is the exception: conda-forge's osx-arm64 package cannot be
    installed (its extension carries a prefix placeholder, and re-signing
    the rewritten file fails on DuckDB's appended signature block), so
    httpfs comes from DuckDB's own repository instead -- signed, verified
    on load, and cached in DuckDB's default ~/.duckdb.

    `token`, when given, is installed as an http secret scoped to `base`.
    """
    if sys.platform == "darwin":
        con = duckdb.connect(config={
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
        })
        try:
            con.execute("INSTALL httpfs")
            con.execute("LOAD httpfs")
        except duckdb.Error as exc:
            raise SnapshotError(
                "could not install DuckDB's httpfs extension from "
                "extensions.duckdb.org ({}). On macOS it is fetched there on "
                "first use and cached in ~/.duckdb.".format(
                    str(exc).splitlines()[0])) from exc
    else:
        ext_dir = os.path.join(sys.prefix, "duckdb", "extensions")
        con = duckdb.connect(config={
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
            "allow_unsigned_extensions": True,
            "extension_directory": ext_dir,
        })
        try:
            con.execute("LOAD httpfs")
        except duckdb.Error as exc:
            raise SnapshotError(
                "DuckDB's httpfs extension is not installed ({}). Install "
                "duckdb-extension-httpfs from conda-forge; it is not fetched "
                "from the network at first use.".format(
                    str(exc).splitlines()[0])) from exc
    # httpfs otherwise verifies TLS against the host's system bundle, which
    # can predate a root the OSDF caches use (RHEL 8's 2022 bundle lacks
    # SSL.com TLS RSA Root CA 2022); the environment's own bundle is current.
    # GLOBAL: queries run on cursors, which are new connections and do not
    # inherit a plain SET.
    cafile = ssl.get_default_verify_paths().cafile
    if cafile:
        con.execute("SET GLOBAL ca_cert_file = " + _sql_literal(cafile))
    if token:
        _set_secret(duckdb, con, token, base)
    con.execute("SET enable_object_cache = true")
    return con


def _sql_literal(text):
    return "'" + text.replace("'", "''") + "'"


def _create_secret(token, base):
    # CREATE SECRET does not take bound parameters (DuckDB 1.5), so the
    # token is quoted as a SQL literal.
    # OR REPLACE: a rotation swaps the secret in one statement, so no other
    # cursor ever runs between a DROP and a CREATE with no secret at all.
    # SCOPE: the token goes only to URLs under the snapshot base, not to any
    # https URL a query names. SCOPE is a plain string prefix, hence the
    # trailing slash (".../d3drdb" would also cover ".../d3drdb_other").
    # Probed 2026-10-05 against the real director: a secret scoped to
    # https://osdf-director.osg-htc.org/fdp-d3d/metadata/d3drdb/ survives the
    # director's redirect to a cache (count(*) of _spike/SHOTS_TYPE.parquet =
    # 167631), and one scoped elsewhere gets 403 -- the scope is matched on
    # the requested URL, not the redirect target.
    return ("CREATE OR REPLACE SECRET fdp_snapshot (TYPE http, BEARER_TOKEN {}, "
            "SCOPE {})".format(_sql_literal(token), _sql_literal(base.rstrip("/") + "/")))


def _redact(text, token):
    """`_scrub`, and the raw token too when there is one."""
    text = _scrub(text)
    if token:
        text = text.replace(token, "<redacted>")
    return text


def _set_secret(duckdb, con, token, base):
    """Install the bearer token as DuckDB's http secret, scoped to `base`.
    A failure may echo the statement, token and all, so the error is
    redacted and raised without its cause."""
    try:
        con.execute(_create_secret(token, base))
    except duckdb.Error as exc:
        raise SnapshotError("cannot install the bearer token in DuckDB: {}".format(
            _redact(str(exc), token))) from None


#: DuckDB's own catalog names, and dbo (a catalog dbo would make dbo.X
#: ambiguous). A database by one of them, or by a name that is not a plain
#: identifier, keeps the default catalog: dbo.X and X still resolve,
#: <database>.dbo.X does not.
_RESERVED_CATALOGS = {"memory", "system", "temp", "main", "dbo"}
_CATALOG_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _catalog_for(manifest):
    """The DuckDB catalog the views live in: the source database's own
    name, so code_rundb.dbo.X resolves as on a SQL Server connected to
    code_rundb, or None for the default catalog."""
    db = (manifest.get("source") or {}).get("database") or ""
    if (isinstance(db, str) and _CATALOG_NAME.fullmatch(db)
            and db.lower() not in _RESERVED_CATALOGS):
        return db
    return None


def _search_path(catalog):
    return "{}.dbo".format(catalog) if catalog else "dbo"


def _view_sql(base, sid, table, catalog=None):
    """CREATE VIEW for one manifest table over its Parquet files."""
    if is_local(base):
        urls = [os.path.join(base, sid, f["path"]) for f in table["files"]]
    else:
        urls = ["{}/{}/{}".format(base, sid, f["path"]) for f in table["files"]]
    literal = "[" + ", ".join("'" + u.replace("'", "''") + "'" for u in urls) + "]"
    schema = '"{}".dbo'.format(catalog) if catalog else "dbo"
    return 'CREATE VIEW {}."{}" AS SELECT * FROM read_parquet({})'.format(
        schema, table["name"].replace('"', '""'), literal)


def _define_views(con, base, sid, manifest):
    """The catalog, schema and settings only; returns the catalog name (or
    None). Each table's view is created when a statement first names it
    (SnapshotConnection._ensure_tables): creating a view binds it, which
    reads the Parquet footer, so doing all of them here would cost two
    requests per table before the first query."""
    catalog = _catalog_for(manifest)
    if catalog:
        con.execute("ATTACH ':memory:' AS \"{}\"".format(catalog))
        con.execute('CREATE SCHEMA "{}".dbo'.format(catalog))
    else:
        con.execute("CREATE SCHEMA dbo")
    con.execute("SET search_path = '{}'".format(_search_path(catalog)))
    collation = COLLATIONS[manifest.get("transforms", {}).get("collation", "binary")]
    if collation:
        con.execute("PRAGMA default_collation = '{}'".format(collation))
    return catalog


def _notice_once(name, sid, base_url):
    if name in _noticed:
        return
    _noticed.add(name)
    warnings.warn(
        "{}: reading snapshot {} from {}. For the live database pass "
        "live=True. Silence this with warnings.filterwarnings('ignore', "
        "category=SnapshotNotice).".format(name, sid, base_url),
        SnapshotNotice, stacklevel=4)


def connect(locator, snapshot=None, device=None):
    """A DB-API-shaped connection to one snapshot of `locator`'s database.

    Resolves the snapshot (`resolve`), fetches and validates its manifest,
    opens DuckDB over the manifest's Parquet files and returns a
    SnapshotConnection. Bytes are never checked against the manifest's
    hashes here -- a range read cannot hash a file; `fdp snapshot verify`
    does that. `device` is the device whose token to use (default: the
    default device).
    """
    duckdb = _import_duckdb()
    token = token_for(locator, device=device)           # before resolve_base: no HTTP without it
    base = resolve_base(locator.base_url)
    pinned_before = locator.name in _pinned
    exported_before = os.environ.get(env_var(locator.name))
    sid = resolve(locator, snapshot=snapshot, token=token, device=device)
    try:
        manifest = fetch_manifest(base, sid, token)
    except SnapshotError:
        # A pin this call made for a snapshot that turned out not to exist
        # must not survive it; a value already in the environment -- the
        # user's export, even one naming the same id -- is theirs to keep.
        if not pinned_before:
            _pinned.discard(locator.name)
        if exported_before is None:
            os.environ.pop(env_var(locator.name), None)
        raise
    con = _open_duckdb(duckdb, token, base)
    catalog = _define_views(con, base, sid, manifest)
    _notice_once(locator.name, sid, locator.base_url)
    return SnapshotConnection(con, sid, manifest, locator, base, token, catalog=catalog,
                              device=device)


class SnapshotConnection:
    """What `connect` returns. The shape pd.read_sql and `with` expect."""

    def __init__(self, con, sid, manifest, locator, base, token=None, catalog=None,
                 device=None):
        self._con = con
        self._device = device
        self._catalog = catalog
        self._sid = sid
        self.snapshot = sid
        self.manifest = manifest
        self._locator = locator
        self._base = base
        self._nocase = manifest.get("transforms", {}).get("collation") == "nocase"
        self._excluded = {e["table"].lower(): e.get("reason", "")
                          for e in manifest.get("excluded", [])}
        self._token_seen = token             # the token in DuckDB's secret, if any
        self._tables = {t["name"].lower(): t for t in manifest["tables"]}
        self._views = set()                  # lower-cased names created so far
        self._lock = threading.Lock()    # guards the views and the token

    @property
    def duckdb(self):
        """The native DuckDB connection, for callers who want it."""
        return self._con

    def cursor(self):
        # A DuckDB cursor is a duplicate connection: it shares the database
        # (views, secrets, global settings such as default_collation) but
        # not session settings, and search_path is one of those.
        cur = self._con.cursor()
        cur.execute("SET search_path = '{}'".format(_search_path(self._catalog)))
        return SnapshotCursor(self, cur)

    def close(self):
        self._con.close()

    def commit(self):
        pass

    def rollback(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- used by the cursor --

    def _refresh_token(self, started_with):
        """After a 401/403 on a statement begun with token `started_with`:
        True if a retry may succeed, because another cursor has already
        replaced the token since, or because the environment now holds a
        different one, which this call installs. False if nothing changed.
        """
        auth = self._locator.auth
        if (is_local(self._base) or auth is None or auth.kind != "bearer_token"
                or not auth.env):
            return False
        with self._lock:
            if self._token_seen != started_with:
                return True
            if auth.env == "BEARER_TOKEN":
                from ..device import DEFAULT, DeviceSettings
                settings = DeviceSettings(self._device) if self._device else DEFAULT
                new = settings.token() or ""
            else:
                new = os.environ.get(auth.env, "")
            if not new or new == self._token_seen:
                return False
            import duckdb
            _set_secret(duckdb, self._con, new, self._base)
            self._token_seen = new
            return True

    def _missing_table(self, text):
        """The manifest table a DuckDB table-not-found error names, or None."""
        m = re.search(r"Table with name (\w+) does not exist", text)
        if not m or m.group(1).lower() not in self._tables:
            return None
        return m.group(1).lower()

    def _bind(self, name):
        """Create manifest table `name`'s view unless it exists. Its errors
        are the caller's to handle, like any statement's."""
        with self._lock:
            if name not in self._views:
                self._con.execute(_view_sql(self._base, self._sid, self._tables[name], self._catalog))
                self._views.add(name)

    def _ensure_tables(self, sql):
        """Create the views `sql` names that do not exist yet.

        Table names come from parsing the already-rewritten statement in
        the DuckDB dialect; the schema part is ignored and case does not
        matter, and CTE names are not tables. Names that are not manifest
        tables are left alone, so DuckDB reports them (with the
        excluded-table hint). This is the fast path only: if sqlglot cannot
        parse the statement nothing is created here, and `execute` binds
        each table DuckDB reports missing (`_missing_table`, `_bind`) and retries.
        """
        import sqlglot
        from sqlglot import exp
        try:
            trees = [t for t in sqlglot.parse(sql, read="duckdb") if t is not None]
        except sqlglot.errors.SqlglotError:
            return
        names = set()
        for tree in trees:
            ctes = {c.alias.lower() for c in tree.find_all(exp.CTE)}
            names |= {t.name.lower() for t in tree.find_all(exp.Table)} - ctes
        with self._lock:
            for name in sorted(names & set(self._tables) - self._views):
                self._con.execute(_view_sql(self._base, self._sid, self._tables[name], self._catalog))
                self._views.add(name)

    def _explain(self, exc, note):
        """A DuckDB error as a SnapshotError a user can act on."""
        msg = _redact(str(exc), self._token_seen).strip()
        m = re.search(r"Table with name (\w+) does not exist", msg)
        if m and m.group(1).lower() in self._excluded:
            msg += ("\n{} is excluded from snapshots of this database "
                    "(reason recorded in the manifest: {!r}).".format(
                        m.group(1).upper(), self._excluded[m.group(1).lower()]))
        if note:
            msg += "\n" + note
        return SnapshotError("[snapshot {}] DuckDB {}: {}".format(
            self.snapshot, type(exc).__name__, msg))


#: an HTTP auth refusal in a DuckDB error, as httpfs words it
_AUTH_FAILURE = re.compile(r"HTTP (401|403)\b")
#: a TLS verification failure, as httpfs words it. The director picks a cache
#: per request, so it is retried: in 2026-11 snapshot reads failed TLS
#: intermittently even with a current CA bundle, while every cache probed
#: verified, and httpfs never names the cache it was redirected to.
_TLS_FAILURE = re.compile(r"SSL peer certificate or SSH remote key was not OK")
#: retries after a TLS failure, and the pause before each
TLS_RETRIES = 2
TLS_RETRY_PAUSE = 1.0


class SnapshotCursor:
    def __init__(self, conn, cur):
        self._conn = conn
        self._cur = cur

    def execute(self, sql, params=None):
        from . import _tsql
        import duckdb
        rewritten, style, note = _tsql.rewrite(sql, nocase=self._conn._nocase)
        if style == "named" and not isinstance(params, dict):
            raise ValueError("%(name)s placeholders need a mapping of parameters")
        if style == "qmark" and params is not None and isinstance(params, dict):
            raise ValueError("%s placeholders need a sequence of parameters")
        conn = self._conn
        started_with = conn._token_seen
        reauthorized = False
        tls_retries = 0
        bound = 0
        pending_bind = None    # a table DuckDB reported missing, bound in the try
        while True:
            try:
                if pending_bind is not None:
                    conn._bind(pending_bind)
                    pending_bind = None
                conn._ensure_tables(rewritten)
                if params is None:
                    self._cur.execute(rewritten)
                else:
                    self._cur.execute(rewritten, params)
                return self
            except duckdb.Error as exc:
                text = str(exc)
                auth_failure = _AUTH_FAILURE.search(text)
                if auth_failure and not reauthorized and conn._refresh_token(started_with):
                    reauthorized = True        # one re-read of the token, one retry
                    continue
                if _TLS_FAILURE.search(text) and tls_retries < TLS_RETRIES:
                    tls_retries += 1
                    warnings.warn(
                        "[snapshot {}] TLS verification failed reading the "
                        "snapshot; retrying through another cache ({}/{})".format(
                            conn.snapshot, tls_retries, TLS_RETRIES), RuntimeWarning)
                    time.sleep(TLS_RETRY_PAUSE)
                    continue
                missing = (None if auth_failure
                           or not isinstance(exc, duckdb.CatalogException)
                           else conn._missing_table(text))
                if missing is not None and bound < len(conn._tables):
                    pending_bind = missing
                    bound += 1
                    continue
                if auth_failure:
                    why = ("even with the token re-read from the environment"
                           if reauthorized else "and the bearer token has not changed")
                    raise SnapshotError(
                        "[snapshot {}] not authorized (HTTP 401/403) {}; run "
                        "`fdp login`. {}".format(
                            conn.snapshot, why,
                            _redact(text, conn._token_seen).splitlines()[0])) from None
                raise self._conn._explain(exc, note) from None

    def fetchone(self):
        return self._cur.fetchone()

    def fetchmany(self, size=1):
        return self._cur.fetchmany(size)

    def fetchall(self):
        return self._cur.fetchall()

    @property
    def description(self):
        return self._cur.description

    @property
    def rowcount(self):
        return self._cur.rowcount

    def __iter__(self):
        row = self._cur.fetchone()
        while row is not None:
            yield row
            row = self._cur.fetchone()

    def close(self):
        self._cur.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
