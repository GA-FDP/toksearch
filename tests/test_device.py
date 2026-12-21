# Copyright 2024 General Atomics
# Licensed under the Apache License, Version 2.0.

import base64
import json
import os
import pickle
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from toksearch.device import DEFAULT, DeviceSettings, UnknownDevice

CMOD_PATH = "pelican://osg-htc.org:443::/fdp-cmod/cmod_archive/~t"


def _jwt(exp_offset):
    claims = {"exp": int(time.time()) + exp_offset}
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
    return "h." + payload.rstrip("=") + ".s"


def _env(**kw):
    return mock.patch.dict(os.environ, kw)


def _empty_home():
    return mock.patch.object(Path, "home", return_value=Path(tempfile.mkdtemp()))


class TestResolve(unittest.TestCase):
    def test_none_is_the_default_device(self):
        self.assertIs(DeviceSettings.resolve(None), DEFAULT)

    def test_named_device_snapshots_its_settings(self):
        env = {"FDP_DEV_CMOD_default_tree_path": CMOD_PATH,
               "FDP_DEV_CMOD_BEARER_TOKEN": "secret",
               "FDP_DEV_CMOD_FDP_STORE_CATALOG": "catalog_x",
               "FDP_DEV_D3D_default_tree_path": "d3d"}
        s = DeviceSettings.resolve("cmod", env)
        self.assertEqual(s.device, "cmod")
        self.assertEqual(s.values, (("default_tree_path", CMOD_PATH),))

    def test_unknown_device(self):
        with self.assertRaises(UnknownDevice) as cm:
            DeviceSettings.resolve("cmod", {})
        self.assertIn("FDP_DEV_CMOD_", str(cm.exception))
        self.assertIn("fdp run", str(cm.exception))

    def test_pickles_without_the_token(self):
        env = {"FDP_DEV_CMOD_default_tree_path": CMOD_PATH,
               "FDP_DEV_CMOD_BEARER_TOKEN": "secret-cmod"}
        s = DeviceSettings.resolve("cmod", env)
        self.assertNotIn(b"secret-cmod", pickle.dumps(s))
        self.assertEqual(pickle.loads(pickle.dumps(s)), s)


class TestGet(unittest.TestCase):
    def test_default_reads_the_live_environment(self):
        with _env(default_tree_path="raw"):
            self.assertEqual(DEFAULT.get("default_tree_path"), "raw")

    def test_named_reads_its_snapshot_only(self):
        s = DeviceSettings("cmod", (("default_tree_path", CMOD_PATH),))
        with _env(default_tree_path="raw", FDP_STORE_ROOT="d3d-root"):
            self.assertEqual(s.get("default_tree_path"), CMOD_PATH)
            self.assertIsNone(s.get("FDP_STORE_ROOT"))

    def test_with_values_adds_and_skips_empty(self):
        s = DeviceSettings("cmod", (("a", "1"),))
        self.assertEqual(s.with_values(FDP_STORE_CATALOG="c").get("FDP_STORE_CATALOG"), "c")
        self.assertIs(s.with_values(FDP_STORE_CATALOG=None), s)


class TestToken(unittest.TestCase):
    CMOD = DeviceSettings("cmod", (("default_tree_path", CMOD_PATH),))

    def test_named_device_variable_first(self):
        env = {"FDP_DEV_CMOD_BEARER_TOKEN": "tok-cmod", "BEARER_TOKEN": "tok-d3d",
               "FDP_DEFAULT_DEVICE": "d3d"}
        self.assertEqual(self.CMOD.token(env), "tok-cmod")

    def test_raw_token_belongs_to_the_default_device(self):
        env = {"BEARER_TOKEN": "tok-d3d", "FDP_DEFAULT_DEVICE": "d3d"}
        with _empty_home():
            self.assertIsNone(self.CMOD.token(env))

    def test_raw_token_used_when_the_device_is_the_default(self):
        env = {"BEARER_TOKEN": "tok", "FDP_DEFAULT_DEVICE": "cmod"}
        self.assertEqual(self.CMOD.token(env), "tok")

    def test_raw_token_used_when_no_default_is_named(self):
        self.assertEqual(self.CMOD.token({"BEARER_TOKEN": "tok"}), "tok")

    def test_expired_env_token_falls_through_to_the_stored_one(self):
        home = Path(tempfile.mkdtemp())
        (home / ".fdp" / "cache").mkdir(parents=True)
        fresh = _jwt(3600)
        (home / ".fdp" / "cache" / "cmod.token").write_text(fresh)
        env = {"FDP_DEV_CMOD_BEARER_TOKEN": _jwt(-60)}
        self.assertEqual(self.CMOD.token(env, home=home), fresh)

    def test_default_falls_back_to_the_default_devices_stored_token(self):
        home = Path(tempfile.mkdtemp())
        (home / ".fdp" / "cache").mkdir(parents=True)
        fresh = _jwt(3600)
        (home / ".fdp" / "cache" / "d3d.token").write_text(fresh)
        self.assertEqual(DEFAULT.token({"FDP_DEFAULT_DEVICE": "d3d"}, home=home), fresh)
        self.assertIsNone(DEFAULT.token({}, home=home))


if __name__ == "__main__":
    unittest.main()
