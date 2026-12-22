# Copyright 2024 General Atomics
# Licensed under the Apache License, Version 2.0.

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from toksearch import Pipeline
from toksearch import device as _device
from toksearch.backend.serial import SerialRecordSet
from toksearch.device import UnknownDevice
from toksearch.signal.signal import Signal

CMOD_PATH = "pelican://osg-htc.org:443::/fdp-cmod/cmod_archive/~t"
D3D_PATH = "pelican://osg-htc.org:443::/fdp-d3d/archives/mdsplus/shots/~t"


def _tree_path(rec):
    rec["tree_path"] = os.environ.get("default_tree_path")


def _worker_env(rec):
    rec["pid"] = os.getpid()
    rec["tree_path"] = os.environ.get("default_tree_path")
    rec["catalog"] = os.environ.get("FDP_STORE_CATALOG")


class _EnvSignal(Signal):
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


class _CmodOnly(_EnvSignal):
    device = "cmod"


def _active(rec):
    rec["active"] = _device._ACTIVE is not None


class PipelineDeviceCase(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {
            "default_tree_path": D3D_PATH,
            "FDP_DEFAULT_DEVICE": "d3d",
            "FDP_DEV_CMOD_default_tree_path": CMOD_PATH,
        })
        env.start()
        self.addCleanup(env.stop)
        home = mock.patch.object(Path, "home", return_value=Path(tempfile.mkdtemp()))
        home.start()
        self.addCleanup(home.stop)


class TestConstruction(PipelineDeviceCase):
    def test_default(self):
        self.assertIsNone(Pipeline([1])._settings.device)

    def test_named(self):
        self.assertEqual(Pipeline([1], device="cmod")._settings.device, "cmod")

    def test_unknown_device(self):
        with self.assertRaises(UnknownDevice):
            Pipeline([1], device="nstx")

    def test_a_continuation_inherits(self):
        child = Pipeline(Pipeline([1], device="cmod"))
        self.assertEqual(child._settings.device, "cmod")

    def test_a_continuation_cannot_switch(self):
        with self.assertRaises(ValueError):
            Pipeline(Pipeline([1], device="cmod"), device="d3d")

    def test_from_catalog_passes_the_device(self):
        self.assertEqual(
            Pipeline.from_catalog("latest", [1], device="cmod")._settings.device,
            "cmod")


class TestBind(PipelineDeviceCase):
    def test_fetch_binds_a_copy(self):
        sig = _EnvSignal()
        pipe = Pipeline([1], device="cmod")
        pipe.fetch("x", sig)
        bound = pipe._operations[0].signal
        self.assertIsNot(bound, sig)
        self.assertEqual(bound.settings.device, "cmod")
        self.assertIsNone(sig.settings.device)

    def test_a_signal_bound_elsewhere_is_refused(self):
        pipe = Pipeline([1], device="cmod")
        with self.assertRaises(ValueError) as cm:
            pipe.fetch("x", _D3DOnly())
        self.assertIn("d3d", str(cm.exception))
        self.assertIn("cmod", str(cm.exception))

    def test_a_signal_bound_to_the_default_device_is_fine(self):
        Pipeline([1]).fetch("x", _D3DOnly())

    def test_fetch_dataset_binds_too(self):
        pipe = Pipeline([1], device="cmod")
        pipe.fetch_dataset("ds", {"x": _EnvSignal()})
        self.assertEqual(pipe._operations[0].signal.settings.device, "cmod")


class TestScope(PipelineDeviceCase):
    def _pipes(self):
        d3d = Pipeline([198873])
        d3d.fetch("sig", _EnvSignal())
        d3d.map(_tree_path)
        cmod = Pipeline([1160930033], device="cmod")
        cmod.fetch("sig", _EnvSignal())
        cmod.map(_tree_path)
        return d3d, cmod

    def _check(self, compute, default_env_reaches_workers):
        d3d, cmod = self._pipes()
        (c,) = list(compute(cmod))
        (d,) = list(compute(d3d))
        # The named device arrives pickled with the operations, so even a
        # reused worker (spawned before this test patched os.environ) sees it.
        self.assertEqual(c["tree_path"], CMOD_PATH)
        self.assertEqual(c["sig"]["data"], CMOD_PATH)
        # The default device reads the worker's own environment, as always;
        # a reused loky worker has the environment it was spawned with.
        if default_env_reaches_workers:
            self.assertEqual(d["tree_path"], D3D_PATH)
            self.assertEqual(d["sig"]["data"], D3D_PATH)
        else:
            self.assertNotEqual(d["tree_path"], CMOD_PATH)
            self.assertNotEqual(d["sig"]["data"], CMOD_PATH)
        self.assertEqual(os.environ["default_tree_path"], D3D_PATH)

    def test_serial(self):
        self._check(lambda p: p.compute_serial(), True)

    def test_multiprocessing(self):
        self._check(lambda p: p.compute_multiprocessing(num_workers=2), False)

    def test_compute_shot(self):
        _, cmod = self._pipes()
        self.assertEqual(cmod.compute_shot(1160930033)["tree_path"], CMOD_PATH)


class TestReusedWorker(PipelineDeviceCase):
    """A loky worker runs a named-device run, then a default one."""

    def setUp(self):
        super().setUp()
        env = mock.patch.dict(os.environ, {"FDP_STORE_CATALOG": "catalog_d3d"})
        env.start()
        self.addCleanup(env.stop)
        # Spawn fresh workers inside this test's environment, so the default
        # run has a known raw value to come back to. num_workers=1 would run
        # in-process (joblib's sequential backend), so two workers it is.
        from joblib.externals.loky import get_reusable_executor
        get_reusable_executor().shutdown(wait=True)

    def _run(self, pipe):
        pipe.map(_worker_env)
        return list(pipe.compute_multiprocessing(num_workers=2))

    def test_default_run_after_cmod_sees_the_raw_values(self):
        cmod = self._run(Pipeline([1160930033, 1160930034], device="cmod"))
        (d,) = self._run(Pipeline([198873]))
        self.assertEqual(len(cmod), 2)
        for c in cmod:
            self.assertNotEqual(c["pid"], os.getpid())
            self.assertEqual(c["tree_path"], CMOD_PATH)
            self.assertIsNone(c["catalog"])
        self.assertNotEqual(d["pid"], os.getpid())
        self.assertEqual(d["tree_path"], D3D_PATH)
        self.assertEqual(d["catalog"], "catalog_d3d")

    def test_the_device_catalog_reaches_the_worker(self):
        with mock.patch.dict(os.environ,
                             {"FDP_DEV_CMOD_FDP_STORE_CATALOG": "catalog_x"}):
            (c,) = self._run(Pipeline([1160930033], device="cmod"))
        self.assertNotEqual(c["pid"], os.getpid())
        self.assertEqual(c["catalog"], "catalog_x")
        self.assertEqual(c["tree_path"], CMOD_PATH)
        self.assertEqual(os.environ["FDP_STORE_CATALOG"], "catalog_d3d")


class TestProvenance(PipelineDeviceCase):
    def test_run_context_names_the_device(self):
        pipe = Pipeline([1], device="cmod")
        pipe.fetch("x", _EnvSignal())
        ctx = pipe._run_context(SerialRecordSet, None)
        self.assertEqual(ctx.device, "cmod")
        self.assertEqual(ctx.signals["x"]["device"], "cmod")


class TestSettle(PipelineDeviceCase):
    def test_a_bound_signal_settles_the_device(self):
        pipe = Pipeline([1])
        pipe.fetch("x", _CmodOnly())
        self.assertEqual(pipe._settings.device, "cmod")

    def test_an_unbound_signal_fetched_first_reads_the_settled_device(self):
        pipe = Pipeline([1160930033])
        pipe.fetch("a", _EnvSignal())
        pipe.fetch("b", _CmodOnly())
        self.assertEqual(pipe._operations[0].signal.settings.device, "cmod")
        (rec,) = list(pipe.compute_serial())
        self.assertEqual(rec["a"]["data"], CMOD_PATH)

    def test_two_devices_raise(self):
        pipe = Pipeline([1])
        pipe.fetch("a", _CmodOnly())
        with self.assertRaises(ValueError) as cm:
            pipe.fetch("b", _D3DOnly())
        self.assertIn("cmod", str(cm.exception))
        self.assertIn("d3d", str(cm.exception))

    def test_a_continuation_settles_without_touching_its_parent(self):
        parent = Pipeline([1])
        parent.fetch("a", _EnvSignal())
        child = Pipeline(parent)
        child.fetch("b", _CmodOnly())
        self.assertEqual(child._operations[0].signal.settings.device, "cmod")
        self.assertIsNone(parent._device)
        self.assertIsNone(parent._operations[0].signal.settings.device)

    def test_a_continuation_inherits_a_settled_device(self):
        parent = Pipeline([1])
        parent.fetch("a", _CmodOnly())
        with self.assertRaises(ValueError):
            Pipeline(parent).fetch("b", _D3DOnly())

    def test_a_d3d_signal_under_a_cmod_default(self):
        with mock.patch.dict(os.environ, {
                "FDP_DEFAULT_DEVICE": "cmod",
                "default_tree_path": CMOD_PATH,
                "FDP_DEV_D3D_default_tree_path": D3D_PATH}):
            pipe = Pipeline([198873])
            pipe.fetch("x", _D3DOnly())
            pipe.map(_tree_path)
            (rec,) = list(pipe.compute_serial())
            self.assertEqual(os.environ["default_tree_path"], CMOD_PATH)
        self.assertEqual(rec["x"]["data"], D3D_PATH)
        self.assertEqual(rec["tree_path"], D3D_PATH)

    def test_the_run_catalog_reaches_a_signal_settled_pipeline(self):
        with mock.patch.dict(os.environ,
                             {"FDP_DEV_CMOD_FDP_STORE_CATALOG": "catalog_x"}):
            pipe = Pipeline([1160930033])
            pipe.fetch("x", _CmodOnly())
            pipe.map(_worker_env)
            (rec,) = list(pipe.compute_serial())
        self.assertEqual(rec["catalog"], "catalog_x")
        self.assertEqual(rec["tree_path"], CMOD_PATH)

    def test_a_default_pipeline_under_fdp_run_changes_nothing(self):
        # An opaque token, so a stale one in the runner's env cannot make the
        # scope swap in a stored one.
        with mock.patch.dict(os.environ,
                             {"FDP_DEV_D3D_default_tree_path": D3D_PATH,
                              "BEARER_TOKEN": "tok"}):
            pipe = Pipeline([198873])
            pipe.fetch("x", _EnvSignal())
            pipe.map(_active)
            self.assertEqual(pipe._settings.device, "d3d")
            (rec,) = list(pipe.compute_serial())
        self.assertFalse(rec["active"])
        self.assertEqual(rec["x"]["data"], D3D_PATH)


if __name__ == "__main__":
    unittest.main()
