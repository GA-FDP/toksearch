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


def _home(case):
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    home = Path(tmp.name)
    (home / ".fdp" / "cache").mkdir(parents=True)
    return home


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
        self.assertIsNone(self.CMOD.token(env, home=_home(self)))

    def test_raw_token_used_when_the_device_is_the_default(self):
        env = {"BEARER_TOKEN": "tok", "FDP_DEFAULT_DEVICE": "cmod"}
        self.assertEqual(self.CMOD.token(env), "tok")

    def test_raw_token_used_when_no_default_is_named(self):
        self.assertEqual(self.CMOD.token({"BEARER_TOKEN": "tok"}), "tok")

    def test_expired_env_token_falls_through_to_the_stored_one(self):
        home = _home(self)
        fresh = _jwt(3600)
        (home / ".fdp" / "cache" / "cmod.token").write_text(fresh)
        env = {"FDP_DEV_CMOD_BEARER_TOKEN": _jwt(-60)}
        self.assertEqual(self.CMOD.token(env, home=home), fresh)

    def test_default_falls_back_to_the_default_devices_stored_token(self):
        home = _home(self)
        fresh = _jwt(3600)
        (home / ".fdp" / "cache" / "d3d.token").write_text(fresh)
        self.assertEqual(DEFAULT.token({"FDP_DEFAULT_DEVICE": "d3d"}, home=home), fresh)
        self.assertIsNone(DEFAULT.token({}, home=home))

    def test_blank_env_token_loses_to_the_stored_one(self):
        home = _home(self)
        fresh = _jwt(3600)
        (home / ".fdp" / "cache" / "cmod.token").write_text(fresh)
        for blank in ("", "  \n"):
            env = {"FDP_DEV_CMOD_BEARER_TOKEN": blank}
            self.assertEqual(self.CMOD.token(env, home=home), fresh)

    def test_env_token_is_stripped(self):
        env = {"FDP_DEV_CMOD_BEARER_TOKEN": " tok\n"}
        self.assertEqual(self.CMOD.token(env), "tok")

    def test_default_device_name_matches_by_prefix(self):
        env = {"BEARER_TOKEN": "tok", "FDP_DEFAULT_DEVICE": "CMOD"}
        self.assertEqual(self.CMOD.token(env), "tok")
        mastu = DeviceSettings("mast-u", (("a", "1"),))
        env = {"BEARER_TOKEN": "tok", "FDP_DEFAULT_DEVICE": "mast_u"}
        self.assertEqual(mastu.token(env), "tok")

    def test_default_with_a_raw_token(self):
        self.assertEqual(DEFAULT.token({"BEARER_TOKEN": "tok"}), "tok")

    def test_default_expired_raw_token_falls_back_to_the_legacy_file(self):
        home = _home(self)
        fresh = _jwt(3600)
        (home / ".fdp" / "token").write_text(fresh)
        env = {"BEARER_TOKEN": _jwt(-60)}
        self.assertEqual(DEFAULT.token(env, home=home), fresh)

    def test_default_without_a_default_device_reads_the_legacy_file(self):
        home = _home(self)
        fresh = _jwt(3600)
        (home / ".fdp" / "token").write_text(fresh)
        self.assertEqual(DEFAULT.token({}, home=home), fresh)


class TestInvariants(unittest.TestCase):
    def test_with_values_refuses_a_token(self):
        s = DeviceSettings("cmod", (("a", "1"),))
        with self.assertRaises(ValueError):
            s.with_values(BEARER_TOKEN="secret")

    def test_with_values_refuses_the_default_device(self):
        with self.assertRaises(ValueError):
            DEFAULT.with_values(FDP_STORE_CATALOG="c")

    def test_values_are_normalized(self):
        s = DeviceSettings("cmod", [("b", "2"), ("a", "1")])
        self.assertEqual(s.values, (("a", "1"), ("b", "2")))
        self.assertEqual(s, DeviceSettings("cmod", (("a", "1"), ("b", "2"))))

    def test_repr_never_holds_the_token(self):
        env = {"FDP_DEV_CMOD_default_tree_path": CMOD_PATH,
               "FDP_DEV_CMOD_BEARER_TOKEN": "secret-cmod"}
        s = DeviceSettings.resolve("cmod", env)
        self.assertNotIn("secret-cmod", repr(s))


if __name__ == "__main__":
    unittest.main()
