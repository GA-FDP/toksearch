# Copyright 2024 General Atomics
# Licensed under the Apache License, Version 2.0.

import os
import pickle
import unittest
from unittest import mock

from toksearch.device import DEFAULT, DeviceSettings
from toksearch.signal.mds import (
    MdsLocalSignal, MdsRemoteSignal, MdsSignal, MdsTreeRegistry)

D3D_RELAY = "fdp://fdp-d3d-origin.example.org:8443/mdsip"
CMOD_PATH = "pelican://osg-htc.org:443::/fdp-cmod/cmod_archive/~t"
CMOD = DeviceSettings("cmod", (("default_tree_path", CMOD_PATH),))


def _d3d_env():
    return mock.patch.dict(os.environ, {"FDP_MDSIP_URL": D3D_RELAY,
                                        "default_tree_path": "d3d",
                                        "FDP_STORE_ROOT": "pelican://d3d/root"})


class TestTransport(unittest.TestCase):
    def test_default_uses_the_relay_as_before(self):
        with _d3d_env():
            sig = MdsSignal(r"\ipmhd", "efit01")
            self.assertIsInstance(sig.sig, MdsRemoteSignal)
            self.assertIs(sig.sig.settings, DEFAULT)

    def test_a_device_without_a_relay_opens_locally(self):
        with _d3d_env():
            sig = MdsSignal.create_local_or_remote_signal(
                r"\ip", "magnetics", None, settings=CMOD)
        self.assertIsInstance(sig, MdsLocalSignal)
        self.assertEqual(sig.settings, CMOD)

    def test_a_devices_own_relay(self):
        cmod_relay = CMOD.with_values(FDP_MDSIP_URL="fdp://cmod.example/mdsip")
        with _d3d_env():
            sig = MdsSignal.create_local_or_remote_signal(
                r"\ip", "magnetics", None, settings=cmod_relay)
        self.assertIsInstance(sig, MdsRemoteSignal)
        self.assertEqual(sig.server, "fdp://cmod.example/mdsip")

    def test_device_argument(self):
        with _d3d_env(), mock.patch.dict(
                os.environ, {"FDP_DEV_CMOD_default_tree_path": CMOD_PATH}):
            sig = MdsSignal(r"\ip", "magnetics", device="cmod")
            self.assertIsInstance(sig.sig, MdsLocalSignal)
        self.assertEqual(sig.device, "cmod")

    def test_bind_redoes_the_transport_choice_on_a_copy(self):
        with _d3d_env():
            sig = MdsSignal(r"\ip", "magnetics", dims=("times",))
            bound = sig.bind(CMOD)
            self.assertIsInstance(sig.sig, MdsRemoteSignal)
        self.assertIsInstance(bound.sig, MdsLocalSignal)
        self.assertEqual(bound.sig.treename, "magnetics")
        self.assertEqual(bound.sig.expression, r"\ip")
        self.assertEqual(bound.spec()["device"], "cmod")


    def test_a_bound_signal_survives_pickling(self):
        with _d3d_env():
            sig = MdsSignal(r"\ip", "magnetics", location="pelican",
                            dims=("times", "r"), data_order=("r", "times"),
                            fetch_units=False)
            bound = pickle.loads(pickle.dumps(sig.bind(CMOD)))
        self.assertIsInstance(bound.sig, MdsLocalSignal)
        self.assertEqual(bound.location, "pelican")
        self.assertEqual(tuple(bound.dims), ("times", "r"))
        self.assertEqual(tuple(bound.data_order), ("r", "times"))
        self.assertFalse(bound.with_units)
        self.assertEqual(tuple(bound.sig.dims), ("times", "r"))
        self.assertEqual(tuple(bound.sig.data_order), ("r", "times"))
        self.assertFalse(bound.sig.with_units)
        self.assertEqual(bound.settings.device, "cmod")
        self.assertEqual(bound.sig.settings.device, "cmod")
        self.assertEqual(bound.spec()["device"], "cmod")

class TestStorePath(unittest.TestCase):
    def test_a_named_device_ignores_the_raw_store_root(self):
        with _d3d_env():
            sig = MdsSignal.create_local_or_remote_signal(
                r"\ip", "magnetics", None, settings=CMOD)
            # No root in C-Mod's settings: no store, so no path and no error.
            self.assertEqual(sig._store_path(1160930033, None, None), (None, None))


class TestTreeRegistry(unittest.TestCase):
    def setUp(self):
        MdsTreeRegistry().reset()
        self.addCleanup(MdsTreeRegistry().reset)

    def test_same_tree_and_shot_on_two_devices_are_two_trees(self):
        registry = MdsTreeRegistry()
        with mock.patch.object(MdsTreeRegistry, "_open_tree",
                               side_effect=lambda *a: mock.MagicMock()):
            d3d = registry.open_tree("magnetics", 1234)
            cmod = registry.open_tree("magnetics", 1234, device="cmod")
            again = registry.open_tree("magnetics", 1234, device="cmod")
        self.assertIsNot(d3d, cmod)
        self.assertIs(cmod, again)
        self.assertEqual(set(registry._tree_map["magnetics"]),
                         {(1234, None, None), (1234, None, "cmod")})

    def test_close_tree_sweeps_the_shot_on_every_device(self):
        registry = MdsTreeRegistry()
        with mock.patch.object(MdsTreeRegistry, "_open_tree",
                               side_effect=lambda *a: mock.MagicMock()):
            registry.open_tree("magnetics", 1234)
            registry.open_tree("magnetics", 1234, device="cmod")
        registry.close_tree("magnetics", 1234)
        self.assertEqual(registry._tree_map["magnetics"], {})


class TestLazyTransport(unittest.TestCase):
    def _no_device_env(self):
        base = {k: v for k, v in os.environ.items()
                if not k.startswith("FDP_DEV_") and k not in (
                    "FDP_DEFAULT_DEVICE", "FDP_MDSIP_URL", "default_tree_path")}
        return mock.patch.dict(os.environ, base, clear=True)

    def test_a_named_device_builds_without_its_settings(self):
        with self._no_device_env():
            sig = MdsSignal(r"\ip", "magnetics", device="cmod")
            self.assertEqual(sig.device, "cmod")
            self.assertEqual(sig.spec()["fields"]["expression"], r"\ip")
            self.assertEqual(sig.spec()["fields"]["treename"], "magnetics")
            self.assertEqual(sig.spec()["device"], "cmod")

    def test_the_transport_is_chosen_at_first_use(self):
        with self._no_device_env():
            sig = MdsSignal(r"\ipmhd", "efit01")
        with _d3d_env():
            self.assertIsInstance(sig.sig, MdsRemoteSignal)
            self.assertEqual(sig.sig.server, D3D_RELAY)

    def test_a_bound_copy_chooses_for_its_device(self):
        with _d3d_env():
            sig = MdsSignal(r"\ip", "magnetics")
            self.assertIsInstance(sig.sig, MdsRemoteSignal)
            bound = sig.bind(CMOD)
            self.assertIsInstance(bound.sig, MdsLocalSignal)
            self.assertIsInstance(sig.sig, MdsRemoteSignal)

    def test_a_bad_scheme_still_raises_at_construction(self):
        with self.assertRaises(ValueError):
            MdsSignal("blah", "efit01", location="http://example.org/x")

    def test_the_relay_comes_from_the_settings_not_the_plain_name(self):
        # Inside a cmod scope the plain FDP_MDSIP_URL is still d3d's: the
        # overlay passes it through. The choice must ignore it.
        with _d3d_env():
            bound = MdsSignal(r"\ip", "magnetics").bind(CMOD)
            self.assertIsInstance(bound.sig, MdsLocalSignal)


if __name__ == "__main__":
    unittest.main()
