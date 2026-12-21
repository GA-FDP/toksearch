# Copyright 2024 General Atomics
# Licensed under the Apache License, Version 2.0.

import os
import unittest
from unittest import mock

from toksearch.device import DeviceSettings
from toksearch.signal import store_catalog
from toksearch.signal.store_catalog import CatalogConflict, pin_run

CMOD = DeviceSettings("cmod", (("default_tree_path", "p"),))
CMOD_ROOT = CMOD.with_values(FDP_STORE_ROOT="pelican://cmod/root")
VAR = "FDP_DEV_CMOD_FDP_STORE_CATALOG"


class TestDevicePin(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(store_catalog, "_PINNED_DEVICES", set())
        p.start()
        self.addCleanup(p.stop)
        e = mock.patch.dict(os.environ, {"FDP_STORE_CATALOG": "catalog_d3d"})
        e.start()
        self.addCleanup(e.stop)
        os.environ.pop(VAR, None)

    def test_no_store_root_pins_nothing(self):
        self.assertIsNone(pin_run(None, settings=CMOD))
        self.assertNotIn(VAR, os.environ)

    def test_code_pin_goes_under_the_devices_name(self):
        self.assertEqual(pin_run("catalog_c", settings=CMOD), "catalog_c")
        self.assertEqual(os.environ[VAR], "catalog_c")
        self.assertEqual(os.environ["FDP_STORE_CATALOG"], "catalog_d3d")

    def test_newest_is_resolved_from_the_devices_root(self):
        with mock.patch.object(store_catalog, "_resolve",
                               return_value="catalog_new") as resolve:
            self.assertEqual(pin_run(None, settings=CMOD_ROOT), "catalog_new")
        resolve.assert_called_once_with("pelican://cmod/root")
        self.assertEqual(os.environ[VAR], "catalog_new")

    def test_resolving_hides_the_default_devices_raw_pin(self):
        seen = []

        def record(root):
            seen.append(os.environ.get("FDP_STORE_CATALOG"))
            return "catalog_new"

        with mock.patch.object(store_catalog, "_resolve", side_effect=record):
            pin_run(None, settings=CMOD_ROOT)
        self.assertEqual(seen, [None])
        self.assertEqual(os.environ["FDP_STORE_CATALOG"], "catalog_d3d")

    def test_an_exported_pin_wins_over_resolving(self):
        os.environ[VAR] = "catalog_env"
        self.assertEqual(pin_run(None, settings=CMOD_ROOT), "catalog_env")

    def test_a_second_pin_in_this_process_conflicts(self):
        pin_run("catalog_a", settings=CMOD)
        with self.assertRaises(CatalogConflict) as cm:
            pin_run("catalog_b", settings=CMOD)
        self.assertIn("earlier run", str(cm.exception))

    def test_env_and_code_disagreeing_conflicts(self):
        os.environ[VAR] = "catalog_env"
        with self.assertRaises(CatalogConflict) as cm:
            pin_run("catalog_code", settings=CMOD)
        self.assertIn(VAR, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
