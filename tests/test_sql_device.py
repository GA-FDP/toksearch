# Copyright 2024 General Atomics
# Licensed under the Apache License, Version 2.0.

import base64
import json
import os
import tempfile
import time
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

from fdp_schema import AuthHint, SqlSnapshotLocator

import sql_fixture
from toksearch.device import DeviceSettings
from toksearch.sql import snapshot


def _jwt(exp_offset):
    claims = {"exp": int(time.time()) + exp_offset}
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
    return "h." + payload.rstrip("=") + ".s"


def _loc(env="BEARER_TOKEN"):
    return SqlSnapshotLocator(name="cmoddb", base_url="https://h.example/cmoddb",
                              id_pattern="cmoddb_*",
                              auth=AuthHint(kind="bearer_token", env=env))


class TestTokenFor(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        p = mock.patch.object(Path, "home", return_value=self.home)
        p.start()
        self.addCleanup(p.stop)

    def test_a_device_reads_its_own_token(self):
        with mock.patch.dict(os.environ, {"FDP_DEV_CMOD_BEARER_TOKEN": "tok-cmod",
                                          "BEARER_TOKEN": "tok-d3d",
                                          "FDP_DEFAULT_DEVICE": "d3d"}):
            self.assertEqual(snapshot.token_for(_loc(), device="cmod"), "tok-cmod")
            self.assertEqual(snapshot.token_for(_loc()), "tok-d3d")

    def test_falls_back_to_the_login_cache(self):
        (self.home / ".fdp" / "cache").mkdir(parents=True)
        fresh = _jwt(3600)
        (self.home / ".fdp" / "cache" / "cmod.token").write_text(fresh)
        with mock.patch.dict(os.environ, {"FDP_DEFAULT_DEVICE": "d3d"}):
            os.environ.pop("FDP_DEV_CMOD_BEARER_TOKEN", None)
            self.assertEqual(snapshot.token_for(_loc(), device="cmod"), fresh)

    def test_other_auth_variables_are_read_as_before(self):
        with mock.patch.dict(os.environ, {"FDP_TEST_AUTH_TOKEN": "t"}):
            self.assertEqual(snapshot.token_for(_loc("FDP_TEST_AUTH_TOKEN"),
                                                device="cmod"), "t")

    def test_none_at_all_is_an_error(self):
        with mock.patch.dict(os.environ, {"FDP_DEFAULT_DEVICE": "d3d"}):
            os.environ.pop("FDP_DEV_CMOD_BEARER_TOKEN", None)
            with self.assertRaises(snapshot.SnapshotError):
                snapshot.token_for(_loc(), device="cmod")


class TestDevicePlumbing(unittest.TestCase):
    def test_connect_tokamak_passes_the_device(self):
        loc = _loc()
        with mock.patch.object(snapshot, "locator_for", return_value=loc), \
             mock.patch("toksearch.sql._snapshot_db.connect") as connect:
            snapshot.connect_tokamak("cmod", "cmoddb")
        connect.assert_called_once_with(loc, snapshot=None, device="cmod")

    def test_settle_resolves_each_locator_for_its_device(self):
        from toksearch.signal import store_catalog
        loc = _loc()
        cats = {"cmod": types.SimpleNamespace(locators=[loc])}
        with mock.patch.object(store_catalog, "_have_duckdb", return_value=True), \
             mock.patch("toksearch.sql.mssql._discover_catalogs", return_value=cats), \
             mock.patch.object(snapshot, "resolve", return_value="cmoddb_1") as resolve, \
             mock.patch.object(store_catalog, "_SQL_SETTLE_FAILED", set()):
            self.assertEqual(store_catalog.settle_sql_snapshots(), {"cmoddb": "cmoddb_1"})
        self.assertEqual(resolve.call_args.kwargs["device"], "cmod")

    def test_catalog_pairing_reads_the_devices_root(self):
        cmod = DeviceSettings("cmod", (("default_tree_path", "p"),))
        with mock.patch.dict(os.environ, {"FDP_STORE_ROOT": "file:///nonexistent",
                                          "FDP_STORE_CATALOG": "catalog_d3d"}):
            self.assertIsNone(snapshot.catalog_pairing("cmoddb", None, settings=cmod))

    def test_catalog_pairing_uses_the_devices_root_and_pin(self):
        local = Path(tempfile.mkdtemp())
        meta = local / "catalog" / "catalog_cmod" / "meta.json"
        meta.parent.mkdir(parents=True)
        meta.write_text(json.dumps({"sql_snapshots": {"cmoddb": "cmoddb_7"}}))
        with mock.patch.dict(os.environ, {
                "FDP_STORE_ROOT": "file:///nonexistent",
                "FDP_STORE_CATALOG": "catalog_d3d",
                "FDP_DEV_CMOD_FDP_STORE_ROOT": local.as_uri(),
                "FDP_DEV_CMOD_FDP_STORE_CATALOG": "catalog_cmod"}):
            cmod = DeviceSettings.resolve("cmod")
            self.assertEqual(snapshot.catalog_pairing("cmoddb", None, settings=cmod),
                             "cmoddb_7")


class TestD3dBearerToken(unittest.TestCase):
    """The BEARER_TOKEN path for a named device, end to end."""

    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        p = mock.patch.object(Path, "home", return_value=self.home)
        p.start()
        self.addCleanup(p.stop)
        e = mock.patch.dict(os.environ, {"FDP_DEFAULT_DEVICE": "d3d"})
        e.start()
        self.addCleanup(e.stop)
        for k in ("BEARER_TOKEN", "FDP_DEV_D3D_BEARER_TOKEN", "FDP_SQL_SNAPSHOT_D3DDB",
                  "FDP_STORE_ROOT", "FDP_STORE_CATALOG"):
            os.environ.pop(k, None)
        snapshot._pinned.clear()
        snapshot._noticed.clear()

    def test_an_expired_device_token_names_the_device(self):
        os.environ["FDP_DEV_D3D_BEARER_TOKEN"] = _jwt(-3600)
        with self.assertRaises(snapshot.SnapshotError) as cm:
            snapshot.token_for(_loc(), device="d3d")
        self.assertEqual(
            str(cm.exception),
            "no valid bearer token for device d3d (BEARER_TOKEN unset or "
            "expired); run `fdp login`, or run under `fdp run`")

    def test_a_rotated_device_token_is_picked_up(self):
        try:
            import duckdb  # noqa: F401
            import sqlglot  # noqa: F401
        except ImportError:
            self.skipTest("duckdb/sqlglot not installed")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        sql_fixture.build(tmp.name, "d3drdb_20261005T120000Z")
        warnings.simplefilter("ignore", snapshot.SnapshotNotice)
        self.addCleanup(warnings.resetwarnings)
        with sql_fixture.Server(tmp.name, "tokA") as srv:
            loc = SqlSnapshotLocator(
                name="d3ddb", base_url=srv.url, id_pattern="d3drdb_*",
                auth=AuthHint(kind="bearer_token", env="BEARER_TOKEN"))
            os.environ["FDP_DEV_D3D_BEARER_TOKEN"] = "tokA"
            with mock.patch.object(snapshot, "locator_for", return_value=loc), \
                 snapshot.connect_tokamak("d3d", "d3ddb") as conn:
                cur = conn.cursor()
                cur.execute("SELECT count(*) FROM shots")
                self.assertEqual(cur.fetchone()[0], 3)
                srv.token = "tokB"                     # tokA is now refused
                os.environ["FDP_DEV_D3D_BEARER_TOKEN"] = "tokB"
                cur.execute("SELECT count(*) FROM runs")
                self.assertEqual(cur.fetchone()[0], 2)


if __name__ == "__main__":
    unittest.main()
