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
        with mock.patch.dict(os.environ, {}, clear=True):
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


if __name__ == "__main__":
    unittest.main()
