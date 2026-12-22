# Copyright 2024 General Atomics
# Licensed under the Apache License, Version 2.0.

import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from toksearch.device import DEFAULT, DeviceSettings, UnknownDevice
from toksearch.signal.signal import Signal

CMOD_PATH = "pelican://osg-htc.org:443::/fdp-cmod/cmod_archive/~t"
CMOD = DeviceSettings("cmod", (("default_tree_path", CMOD_PATH),))


class _EnvSignal(Signal):
    """Returns the tree path the native libraries would see."""

    def __init__(self):
        super().__init__()
        self.with_units = False

    def _spec_fields(self):
        return {}

    def gather(self, shot, version=None, snapshot=None):
        return {"data": os.environ.get("default_tree_path"), "times": [0]}

    def cleanup_shot(self, shot):
        pass

    def cleanup(self):
        pass


class _D3DOnly(_EnvSignal):
    device = "d3d"


def _home(test):
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    return mock.patch.object(Path, "home", return_value=Path(tmp.name))


class _Rebinds(_EnvSignal):
    rebound = False

    def _rebind(self):
        self.rebound = True


class TestBind(unittest.TestCase):
    def test_an_unbound_signal_is_the_default_device(self):
        self.assertIs(_EnvSignal().settings, DEFAULT)

    def test_binding_to_the_default_returns_the_same_object(self):
        sig = _EnvSignal()
        self.assertIs(sig.bind(DEFAULT), sig)

    def test_binding_to_a_device_copies(self):
        sig = _EnvSignal()
        bound = sig.bind(CMOD)
        self.assertIsNot(bound, sig)
        self.assertEqual(bound.settings, CMOD)
        self.assertIs(sig.settings, DEFAULT)

    def test_binding_a_named_device_to_the_default_keeps_it(self):
        env = {"FDP_DEV_D3D_default_tree_path": "d3d-path"}
        with mock.patch.dict(os.environ, env, clear=True):
            sig = _D3DOnly()
            self.assertIs(sig.bind(DEFAULT), sig)
            self.assertEqual(sig.settings.device, "d3d")
            self.assertEqual(sig.spec()["device"], "d3d")

    def test_a_bound_signal_keeps_its_device_when_bound_to_the_default(self):
        bound = _EnvSignal().bind(CMOD)
        self.assertIs(bound.bind(DEFAULT), bound)
        self.assertEqual(bound.settings, CMOD)

    def test_binding_calls_rebind_on_the_copy_only(self):
        sig = _Rebinds()
        bound = sig.bind(CMOD)
        self.assertTrue(bound.rebound)
        self.assertFalse(sig.rebound)

    def test_a_bound_signal_pickles(self):
        bound = _EnvSignal().bind(CMOD)
        back = pickle.loads(pickle.dumps(bound))
        self.assertEqual(back.settings, CMOD)
        self.assertEqual(back.spec(), bound.spec())

    def test_a_class_device_is_resolved_lazily(self):
        with mock.patch.dict(os.environ, {"FDP_DEFAULT_DEVICE": "cmod"}, clear=True):
            sig = _D3DOnly()                       # constructing never needs fdp run
            with self.assertRaises(UnknownDevice):
                sig.fetch(1)


class TestFetchScope(unittest.TestCase):
    def test_a_bound_signal_reads_its_device(self):
        with mock.patch.dict(os.environ, {"default_tree_path": "d3d"}), _home(self):
            self.assertEqual(_EnvSignal().bind(CMOD).fetch(1)["data"], CMOD_PATH)
            self.assertEqual(os.environ["default_tree_path"], "d3d")

    def test_an_unbound_signal_reads_the_environment(self):
        with mock.patch.dict(os.environ, {"default_tree_path": "d3d"}):
            self.assertEqual(_EnvSignal().fetch(1)["data"], "d3d")


class TestSpec(unittest.TestCase):
    def test_unbound_spec_is_unchanged(self):
        self.assertNotIn("device", _EnvSignal().spec())

    def test_bound_spec_names_the_device(self):
        self.assertEqual(_EnvSignal().bind(CMOD).spec()["device"], "cmod")

    def test_class_device_is_named(self):
        self.assertEqual(_D3DOnly().spec()["device"], "d3d")


class _D3dClassSignal(Signal):
    device = "d3d"

    def __init__(self):
        super().__init__()
        self.with_units = False

    def _spec_fields(self):
        return {}

    def gather(self, shot, version=None, snapshot=None):
        return {"data": [0], "times": [0]}

    def cleanup_shot(self, shot):
        pass

    def cleanup(self):
        pass


def _clean_env(**kw):
    base = {k: v for k, v in os.environ.items()
            if not k.startswith("FDP_DEV_")
            and k not in ("FDP_DEFAULT_DEVICE", "BEARER_TOKEN", "FDP_STORE_CATALOG")}
    base.update(kw)
    return mock.patch.dict(os.environ, base, clear=True)


class TestClassDeviceSettings(unittest.TestCase):
    def test_builds_anywhere(self):
        with _clean_env(FDP_DEFAULT_DEVICE="cmod"):
            _D3dClassSignal()

    def test_its_snapshot_under_fdp_run(self):
        with _clean_env(FDP_DEFAULT_DEVICE="cmod", FDP_DEV_D3D_default_tree_path="x"):
            self.assertEqual(_D3dClassSignal().settings.device, "d3d")

    def test_the_plain_environment_when_d3d_is_the_default(self):
        with _clean_env(FDP_DEFAULT_DEVICE="d3d"):
            self.assertIs(_D3dClassSignal().settings, DEFAULT)

    def test_the_plain_environment_outside_fdp_run(self):
        with _clean_env():
            self.assertIs(_D3dClassSignal().settings, DEFAULT)
            self.assertEqual(_D3dClassSignal().fetch(1)["data"], [0])

    def test_unknown_when_another_device_is_the_default(self):
        with _clean_env(FDP_DEFAULT_DEVICE="cmod"):
            with self.assertRaises(UnknownDevice):
                _D3dClassSignal().settings

    def test_spec_keeps_the_class_device_after_a_read(self):
        with _clean_env():
            sig = _D3dClassSignal()
            sig.fetch(1)
            self.assertEqual(sig.spec()["device"], "d3d")


if __name__ == "__main__":
    unittest.main()
