# Copyright 2024 General Atomics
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

from __future__ import print_function
import unittest
import numpy as np
import xarray as xr

# from toksearch import ShotPipeline
# from toksearch import XarrayShotData

from toksearch import Pipeline
from toksearch import Signal
from toksearch import XarrayAligner
from toksearch.pipeline.dataset import merge_val

from toksearch.signal.mock_signal import MockSignal

# class MockSignal(Signal):
#    #TODO: Make this actually inherit from signal
#    default_d = np.arange(4)
#    default_t = np.arange(4)
#
#    def __init__(self, data, times, dims=('times',)):
#        self.data = data
#        self.times = times
#        self.dims = dims
#
#
#    def fetch(self, shot):
#        return {'data': self.data, 'times': self.times}
#
#    def fetch_as_xarray(self, shot):
#        import xarray as xr
#        signal_as_dict = self.fetch(shot)
#        d = signal_as_dict['data']
#        coords = {}
#        dims = ['times']
#        for dim in dims:
#            coords[dim] = signal_as_dict[dim]
#
#        results = xr.DataArray(d, dims=dims, coords=coords)
#        return results
#
#    def cleanup(self):
#        pass
#
#    def cleanup_shot(self, shot):
#        pass


class TestTimebaseAligner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shot = 165920

    @classmethod
    def setUp(self):
        self.pipeline = Pipeline([self.shot])
        t1 = np.arange(10)
        d1 = t1[:]
        sig1 = MockSignal(d1, t1)

        t2 = t1 + 0.4
        d2 = t2[:]
        sig2 = MockSignal(d2, t2)

        self.t1, self.t2, self.d1, self.d2 = t1, t2, d1, d2
        self.pipeline.fetch_dataset("ds", {"s1": sig1, "s2": sig2})

    def _align(self, align_with, method, extrapolate):
        # aligner = XarrayAligner(align_with,
        #                        method=method,
        #                        extrapolate=extrapolate)
        # def alignit(rec):
        #    rec['ds'] = aligner(rec['ds'])
        #    return rec

        # self.pipeline.map(alignit)
        self.pipeline.align("ds", align_with, method=method, extrapolate=extrapolate)

    def test_with_string_input_linear(self):
        self._align("s1", "linear", True)
        res = self.pipeline.compute_shot(self.shot)
        ds = res["ds"]
        # Interpolated floats: scipy 1.18 rounds differently from 1.17 (~1e-14).
        np.testing.assert_allclose(ds.s1, ds.s2, rtol=1e-12, atol=0)
        self.assertFalse(res.errors)

    def test_with_ndarray_input_linear(self):
        timebase = np.arange(10) + 10.0
        self._align(timebase, "linear", True)
        res = self.pipeline.compute_shot(self.shot)
        ds = res["ds"]
        np.testing.assert_allclose(ds.s1, ds.s2, rtol=1e-12, atol=0)
        self.assertFalse(res.errors)

    def test_with_string_input_pad(self):
        self._align("s1", "pad", True)
        res = self.pipeline.compute_shot(self.shot)
        ds = res["ds"]
        self.assertEqual(self.d2[-2], ds["s2"].values[-1])
        self.assertFalse(res.errors)

    def test_with_ndarray_input_pad(self):
        timebase = np.arange(10) + 10.0
        self._align(timebase, "pad", True)
        res = self.pipeline.compute_shot(self.shot)
        ds = res["ds"]
        self.assertTrue(self.d2[-1], ds["s2"].values[-1])
        self.assertFalse(res.errors)

    def test_linear_with_no_dim(self):

        # This will create a field with no times dim
        @self.pipeline.map
        def update_ds(rec):
            rec["ds"] = merge_val(rec["ds"], "x", 1)
            return rec

        self._align("s1", "linear", True)
        res = self.pipeline.compute_shot(self.shot)
        self.assertFalse(res.errors)

    def test_pad_with_no_dim(self):

        # This will create a field with no times dim
        @self.pipeline.map
        def update_ds(rec):
            rec["ds"] = merge_val(rec["ds"], "x", 1)
            return rec

        self._align("s1", "pad", True)
        res = self.pipeline.compute_shot(self.shot)
        self.assertFalse(res.errors)

    def test_with_numeric_input_pad(self):
        orig_ds = self.pipeline.compute_shot(self.shot)
        self._align(2.5, "pad", True)
        res = self.pipeline.compute_shot(self.shot)
        ds = res["ds"]
        dt = ds.times.diff("times").values[0]
        self.assertEqual(dt, 2.5)

    def test_extrapolate_false_linear(self):
        # s1 spans 0..9 and s2 spans 0.4..9.4
        self._align(np.array([-1.0, 0.0, 5.0, 9.2, 20.0]), "linear", False)
        res = self.pipeline.compute_shot(self.shot)
        self.assertFalse(res.errors)
        ds = res["ds"]
        nan = np.nan
        np.testing.assert_allclose(ds.s1, [nan, 0.0, 5.0, nan, nan])
        np.testing.assert_allclose(ds.s2, [nan, nan, 5.0, 9.2, nan])

    def test_extrapolate_false_pad(self):
        self._align(np.array([-1.0, 0.0, 5.0, 9.2, 20.0]), "pad", False)
        res = self.pipeline.compute_shot(self.shot)
        self.assertFalse(res.errors)
        ds = res["ds"]
        nan = np.nan
        np.testing.assert_allclose(ds.s1, [nan, 0.0, 5.0, nan, nan])
        np.testing.assert_allclose(ds.s2, [nan, nan, 4.4, 8.4, nan])

    def test_extrapolate_true_pad_fills_outside_signal_range(self):
        self._align(np.array([-1.0, 0.0, 20.0]), "pad", True)
        res = self.pipeline.compute_shot(self.shot)
        self.assertFalse(res.errors)
        np.testing.assert_allclose(res["ds"].s1, [np.nan, 0.0, 9.0])
        np.testing.assert_allclose(res["ds"].s2, [np.nan, 0.4, 9.4])

    def test_extrapolate_false_pad_keeps_interior_gaps_held(self):
        ds = xr.Dataset(
            {"a": ("times", [np.nan, 1.0, np.nan, 3.0, np.nan])},
            coords={"times": np.arange(5.0)},
        )
        out = XarrayAligner(np.arange(5.0), extrapolate=False)(ds)
        np.testing.assert_allclose(out.a, [np.nan, 1.0, 1.0, 3.0, np.nan])

    def test_extrapolate_false_pad_is_per_channel_and_keeps_other_vars(self):
        ds = xr.Dataset(
            {
                "a": (("times", "ch"), [[1.0, np.nan], [2.0, 5.0], [np.nan, 6.0]]),
                "x": 7,
            },
            coords={"times": np.arange(3.0)},
        )
        out = XarrayAligner(np.arange(3.0), extrapolate=False)(ds)
        np.testing.assert_allclose(out.a, [[1.0, np.nan], [2.0, 5.0], [np.nan, 6.0]])
        self.assertEqual(out.x.item(), 7)
        self.assertEqual(out.x.dtype, ds.x.dtype)

    def test_interp_kwargs_dict_is_not_modified(self):
        kwargs = {}
        XarrayAligner([0, 1], method="linear", interp_kwargs=kwargs)
        self.assertEqual(kwargs, {})

    # def test_with_list_input(self):
    #    pipeline = _create_pipeline(pyfics.FicsXarrayPipeline)
    #    pipeline.fetch('ip_ptdata',  pyfics.PtDataSignal('ip'))
    #    aligner = pyfics.Aligner(range(4000), method='linear')
    #    pipeline.modify(aligner)
    #    res = pipeline.compute_shot(self.shot)
    #    self.assertFalse(res.errors)

    # def test_with_ndarray_input(self):
    #    pipeline = _create_pipeline(pyfics.FicsXarrayPipeline)
    #    pipeline.fetch('ip_ptdata',  pyfics.PtDataSignal('ip'))
    #    aligner = pyfics.Aligner(np.arange(4000), method='linear')
    #    pipeline.modify(aligner)
    #    res = pipeline.compute_shot(self.shot)
    #    self.assertFalse(res.errors)
