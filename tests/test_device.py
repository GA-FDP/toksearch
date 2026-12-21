# Copyright 2024 General Atomics
# Licensed under the Apache License, Version 2.0.

import base64
import contextlib
import json
import os
import pickle
import tempfile
import threading
import time
import unittest
import warnings
from pathlib import Path
from unittest import mock

from toksearch import device
from toksearch.device import DEFAULT, DeviceSettings, UnknownDevice, native_env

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


@contextlib.contextmanager
def _empty_home():
    with tempfile.TemporaryDirectory() as tmp, _env(HOME=tmp):
        yield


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


class TestNativeEnv(unittest.TestCase):
    CMOD = DeviceSettings("cmod", (("MDS_PATH", "/cmod/tdi"),
                                   ("default_tree_path", CMOD_PATH),
                                   ("magnetics_path", "/cmod/mag")))

    def tearDown(self):
        self.assertIsNone(device._STATE["device"])
        self.assertEqual(device._STATE["count"], 0)
        self.assertEqual(device._depth(), 0)

    def test_default_does_nothing(self):
        with _env(default_tree_path="d3d"):
            with native_env(DEFAULT):
                self.assertEqual(os.environ["default_tree_path"], "d3d")

    def test_sets_the_devices_paths_and_restores_them(self):
        with _env(default_tree_path="d3d", MDS_PATH="/d3d/tdi"), _empty_home():
            with native_env(self.CMOD):
                self.assertEqual(os.environ["default_tree_path"], CMOD_PATH)
                self.assertEqual(os.environ["MDS_PATH"], "/cmod/tdi")
                self.assertEqual(os.environ["magnetics_path"], "/cmod/mag")
            self.assertEqual(os.environ["default_tree_path"], "d3d")
            self.assertEqual(os.environ["MDS_PATH"], "/d3d/tdi")
            self.assertNotIn("magnetics_path", os.environ)

    def test_drops_another_devices_tree_variables(self):
        with _env(efit01_path="/d3d/efit"), _empty_home():
            with native_env(self.CMOD):
                self.assertNotIn("efit01_path", os.environ)
            self.assertEqual(os.environ["efit01_path"], "/d3d/efit")

    def test_swaps_the_token(self):
        with _env(BEARER_TOKEN="tok-d3d", FDP_DEFAULT_DEVICE="d3d",
                  FDP_DEV_CMOD_BEARER_TOKEN="tok-cmod"):
            with native_env(self.CMOD):
                self.assertEqual(os.environ["BEARER_TOKEN"], "tok-cmod")
            self.assertEqual(os.environ["BEARER_TOKEN"], "tok-d3d")

    def test_no_token_for_the_device_means_none_inside(self):
        with _env(BEARER_TOKEN="tok-d3d", FDP_DEFAULT_DEVICE="d3d"), _empty_home():
            os.environ.pop("FDP_DEV_CMOD_BEARER_TOKEN", None)
            with native_env(self.CMOD):
                self.assertNotIn("BEARER_TOKEN", os.environ)
            self.assertEqual(os.environ["BEARER_TOKEN"], "tok-d3d")

    def test_the_catalog_pin_rides_in_the_settings(self):
        pinned = self.CMOD.with_values(FDP_STORE_CATALOG="catalog_cmod")
        with _env(FDP_STORE_CATALOG="catalog_d3d"), _empty_home():
            with native_env(pinned):
                self.assertEqual(os.environ["FDP_STORE_CATALOG"], "catalog_cmod")
            with native_env(self.CMOD):
                self.assertNotIn("FDP_STORE_CATALOG", os.environ)
            self.assertEqual(os.environ["FDP_STORE_CATALOG"], "catalog_d3d")

    def test_restores_on_exception(self):
        with _env(default_tree_path="d3d"), _empty_home():
            with self.assertRaises(KeyError):
                with native_env(self.CMOD):
                    raise KeyError("boom")
            self.assertEqual(os.environ["default_tree_path"], "d3d")

    def test_same_device_reentry_is_a_no_op(self):
        pinned = self.CMOD.with_values(FDP_STORE_CATALOG="c")
        with _env(default_tree_path="d3d"), _empty_home():
            with native_env(pinned):
                with native_env(self.CMOD):
                    self.assertEqual(os.environ["FDP_STORE_CATALOG"], "c")
                self.assertEqual(os.environ["default_tree_path"], CMOD_PATH)

    def test_another_device_inside_raises(self):
        mast = DeviceSettings("mast", (("x", "y"),))
        with _empty_home():
            with native_env(self.CMOD):
                with self.assertRaises(RuntimeError):
                    with native_env(mast):
                        pass
                with native_env(DEFAULT):
                    self.assertEqual(os.environ["default_tree_path"], CMOD_PATH)

    def test_device_settings_variables_survive_the_scope(self):
        with _env(FDP_DEV_CMOD_default_tree_path=CMOD_PATH,
                  FDP_DEV_CMOD_MDS_PATH="/cmod/tdi",
                  FDP_DEV_D3D_efit01_path="/d3d/efit"), _empty_home():
            cmod = DeviceSettings.resolve("cmod")
            with native_env(cmod):
                self.assertEqual(os.environ["FDP_DEV_CMOD_default_tree_path"], CMOD_PATH)
                self.assertEqual(os.environ["FDP_DEV_D3D_efit01_path"], "/d3d/efit")
                self.assertEqual(DeviceSettings.resolve("cmod"), cmod)

    def test_uppercase_path_variables_are_left_alone(self):
        with _env(LD_LIBRARY_PATH="/lib/x"), _empty_home():
            with native_env(self.CMOD):
                self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/lib/x")

    def test_thread_inside_a_scope_for_the_same_device(self):
        seen = []

        def read():
            with native_env(self.CMOD):
                seen.append(os.environ["default_tree_path"])

        with _empty_home():
            with native_env(self.CMOD):
                t = threading.Thread(target=read)
                t.start()
                t.join(timeout=10)
                self.assertFalse(t.is_alive())
        self.assertEqual(seen, [CMOD_PATH])

    def test_a_pin_the_active_scope_lacks_raises(self):
        with _empty_home():
            with native_env(self.CMOD):
                with self.assertRaises(RuntimeError):
                    with native_env(self.CMOD.with_values(FDP_STORE_CATALOG="a")):
                        pass

    def test_an_unpinned_scope_inside_a_pinned_one_is_allowed(self):
        with _empty_home():
            with native_env(self.CMOD.with_values(FDP_STORE_CATALOG="a")):
                with native_env(self.CMOD):
                    self.assertEqual(os.environ["FDP_STORE_CATALOG"], "a")

    def test_nested_scopes_pinning_different_catalogs_raise(self):
        with _empty_home():
            with native_env(self.CMOD.with_values(FDP_STORE_CATALOG="a")):
                with self.assertRaises(RuntimeError):
                    with native_env(self.CMOD.with_values(FDP_STORE_CATALOG="b")):
                        pass
                with native_env(self.CMOD.with_values(FDP_STORE_CATALOG="a")):
                    pass

    def test_fork_gives_the_child_a_fresh_lock(self):
        before = device._COND
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            os._exit(0 if device._COND is not before else 1)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(os.waitstatus_to_exitcode(status), 0)

    def test_overlapping_threads_share_the_scope_until_both_exit(self):
        a_in, b_in, a_out, release_b = (threading.Event() for _ in range(4))
        seen = []

        def a():
            with native_env(self.CMOD):
                a_in.set()
                b_in.wait(10)
            a_out.set()

        def b():
            a_in.wait(10)
            with native_env(self.CMOD):
                b_in.set()
                release_b.wait(10)
                seen.append(os.environ["default_tree_path"])

        with _env(default_tree_path="d3d"), _empty_home():
            ta, tb = threading.Thread(target=a), threading.Thread(target=b)
            ta.start(); tb.start()
            self.assertTrue(a_out.wait(10))
            self.assertEqual(os.environ["default_tree_path"], CMOD_PATH)
            release_b.set()
            ta.join(10); tb.join(10)
            self.assertFalse(ta.is_alive() or tb.is_alive())
            self.assertEqual(seen, [CMOD_PATH])
            self.assertEqual(os.environ["default_tree_path"], "d3d")

    def test_another_device_in_another_thread_waits(self):
        d3d = DeviceSettings("d3d", (("default_tree_path", "d3d-tree"),))
        a_in, release_a, b_tried = (threading.Event() for _ in range(3))
        seen = []

        def a():
            with native_env(self.CMOD):
                a_in.set()
                release_a.wait(10)
                seen.append(("a", os.environ["default_tree_path"]))

        def b():
            a_in.wait(10)
            b_tried.set()
            with native_env(d3d):
                seen.append(("b", os.environ["default_tree_path"]))

        with _empty_home():
            ta, tb = threading.Thread(target=a), threading.Thread(target=b)
            ta.start(); tb.start()
            self.assertTrue(b_tried.wait(10))
            time.sleep(0.2)
            self.assertEqual(seen, [])
            release_a.set()
            ta.join(10); tb.join(10)
            self.assertFalse(ta.is_alive() or tb.is_alive())
        self.assertEqual(seen, [("a", CMOD_PATH), ("b", "d3d-tree")])

if __name__ == "__main__":
    unittest.main()
