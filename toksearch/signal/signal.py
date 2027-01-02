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

import copy
import gc
import os
import inspect
import contextlib
import xarray as xr
import numpy as np
from typing import Any, Callable, Optional
import uuid
import warnings
from abc import ABC, abstractmethod

from ..device import DeviceSettings, native_env
from ..provenance.hashing import callable_spec


@contextlib.contextmanager
def _gc_disabled():
    """Context manager that disables the GC for the duration of the block.

    Prevents GC-triggered __del__ from firing mid-way through C library calls
    (e.g. MDSplus _TreeClose), which can cause re-entrant heap corruption.
    GC is restored to its prior state on exit.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


################################################################################
# Signal Abstract Base Class
################################################################################


class Signal(ABC):
    """Abstract base class for signals

    This class is intended to be subclassed to create signals that can be
    fetched from a data source. The class provides a fetch method that
    fetches the data for a given shot, and a fetch_as_xarray method that
    fetches the data as an xarray Dataset object.

    The general idea is that a signal is created with a set of parameters
    that are used to fetch the data for a given shot. The signal is then registered with a
    SignalRegistry object, which keeps track of all signals used in a toksearch
    application. This allows for easy cleanup of all signals (and associated
    resources) when the application is done.

    The fetch method is the main method that needs to be called to fetch the
    data for a shot. It first performs registration of the signal with the 
    SignalRegistry object. It then calls the gather method, which is an abstract
    method that needs to be implemented by subclasses. The gather method is
    responsible for collecting the data for a shot, and should return a dictionary
    containing the data fetched for the signal. The dictionary should contain a
    key 'data' with the data, and keys for each dimension of the data, with the
    values being the values of the dimensions. If the with_units attribute is True,
    the dictionary should also contain a key 'units' with the units of the data and
    dimensions.If a callback function has been set with the set_callback method,
    it is called after the data is fetched.

    Methods:
        fetch: Fetch the data for a shot.

        fetch_as_xarray: Fetch the data for a shot as an xarray DataArray object.

        gather: Abstract method. Collect the data for a shot. This method should be implemented
            by subclasses.

        cleanup_shot: Abstract method. Clean up any resources specific to a shot. For example, if
            an MDSplus tree is opened to fetch data, this method should close the tree.

        cleanup: Abstract method. Clean up any resources shared between shots. For example, if a
            network connection is opened to fetch data (and shared amongst multiple shots),
            this method should close it.

        set_callback: set a callback function to be called after the data is gathered in the fetch method

        set_dims: set the dimensions of the signal

    Note:


        gather, cleanup, and cleanup_shot are abstract methods that need to be implemented
        by subclasses.

    Attributes:
        dims: A list or other iterable of the labels
            for each dimension of the signals data. Most typically, this
            is just time, so the default is ('times',). If, for example,
            you have a time varying profile with, say, a radial dimension,
            you could pass ('times', 'radius'). The order is significant
            since, and in the case of MDSplus, it needs to match the way
            dim_of(0), dim_of(1),... are stored.


        data_order: A list or other iterable of the labels for each dimension of
            the signals data. This is to be used when the dimension order fetched in
            MDSplus, dim(0),dim(1)... does not match the shape of the data stored.
            This list should match the order that the dimensions are stored in the actual data,
            and should be complementary with the dims parameter.

            Ex) If in MDSplus, dim(0) = 'rho', dim(1) = 'times', then the following would be used:
                dims = ('rho','times')

            But, if the data shape (n_times, n_rho), then the following would be used to
            match the data shape:
                data_order = (1,0) or ("times","rho")

        with_units (bool): A boolean flag that indicates whether to fetch the units
            of the signal. If True, the fetch_units method will be called to fetch the
            units of the signal in the fetch method.
    """

    #: The device this signal belongs to, or None for any device. A subclass
    #: that only makes sense for one device sets it on the class.
    device: Optional[str] = None

    # The settings this signal reads. None until bound or first used.
    _settings = None

    def __init__(self):
        self._callback = None
        self._state = {}
        self.dims: Iterable[str] = ("times",)
        self.data_order: Iterable[str] = self.dims
        self.with_units: bool = True

    # Attributes owned by Signal itself. The reflective fallback skips these
    # because they are already reported as top-level spec keys; repeating them
    # inside "fields" would make two spellings of the same fact.
    _SPEC_BASE_ATTRS = frozenset(
        {"_callback", "_state", "dims", "data_order", "with_units", "device"}
    )

    @property
    def settings(self) -> DeviceSettings:
        """The device settings this signal reads.

        Resolved on first use rather than at construction, so a class bound
        to a device can be built anywhere; only reading needs `fdp run`.
        Without that device's ``FDP_DEV_*`` settings, a signal of the default
        device (or of any device when no default is named) reads the plain
        environment.
        """
        if self._settings is None:
            self._settings = DeviceSettings.for_device(self.device)
        return self._settings

    def bind(self, settings: DeviceSettings) -> "Signal":
        """This signal for a pipeline reading *settings*' device.

        Returns itself when nothing changes, otherwise a copy: the original
        is never modified, so one signal object can serve two pipelines.
        Binding to `DEFAULT` changes nothing: a signal with a named device
        keeps it, and an unbound one already reads the default.
        """
        if settings.device is None:
            return self
        if self._settings is not None and self._settings == settings:
            return self
        bound = copy.copy(self)
        bound._settings = settings
        bound._rebind()
        return bound

    def _rebind(self):
        """Redo whatever construction derived from the device's settings.

        Called on the copy ``bind`` returns. Most signals derive nothing.
        """

    def spec(self) -> dict:
        """Return a canonical, JSON-serializable description of this signal.

        The description must be *deterministic*: two signals configured
        identically must produce equal dicts, on any machine. Provenance
        identity depends on it.

        Subclasses describe themselves by implementing ``_spec_fields``. A
        subclass that does not is still usable -- it gets a reflective
        description marked ``spec_incomplete`` rather than an exception,
        because a weak provenance record beats a crashed pipeline.
        """
        fields = self._spec_fields()
        incomplete = fields is None
        if incomplete:
            fields = self._reflective_spec_fields()

        spec = {
            "class": type(self).__name__,
            "module": type(self).__module__,
            "dims": list(self.dims) if self.dims else None,
            "data_order": list(self.data_order) if self.data_order else None,
            "with_units": self.with_units,
            "callback": callable_spec(self._callback),
            "fields": fields,
        }
        device = (self._settings.device if self._settings is not None else None) or self.device
        if device is not None:
            spec["device"] = device
        if incomplete:
            spec["spec_incomplete"] = True
        return spec

    def _spec_fields(self):
        """Return a dict of the fields that define this signal, or None.

        Returning None selects the reflective fallback. Subclasses should
        override this and return only the values that change *what data is
        fetched* -- not caches, connections, or other incidental state.
        """
        return None

    def _reflective_spec_fields(self) -> dict:
        """Best-effort description built from public instance attributes."""
        fields = {}
        for key, value in sorted(vars(self).items()):
            if key.startswith("_") or key in self._SPEC_BASE_ATTRS:
                continue
            if callable(value):
                fields[key] = callable_spec(value)
            else:
                fields[key] = value
        return fields

    def services(self) -> list:
        """Addresses of the services this signal reads from.

        Each is what `toksearch.service_versions` takes: an mdsip server, or
        the ``http(s)://`` address of a point endpoint's versions. Empty for a
        signal that reads files itself.

        Must not use the network: the device's settings are held meanwhile,
        and other threads cannot use theirs.
        """
        return []

    def set_callback(self, func) -> "Signal":
        """Set a callback function to be called after the data is fetched in the fetch method

        Arguments:
            func (function): The callback function to call. The function should take a single
                argument, which is a dictionary containing the data fetched for the signal. The
                function should return a dictionary containing the modified data.

        Returns:
            Signal: The signal object. This allows for chaining of method calls.
                eg signal.set_callback(func).set_dims(dims).fetch(shot)
        """
        self._callback = func
        return self

    def set_dims(self, dims, data_order=None) -> "Signal":
        """Set the dimensions of the signal

        This method sets the dimensions of the signal. The dimensions are used
        to fetch the dimensions of the signal in the fetch_dims method. The
        dimensions are also used to create an xarray Dataset object in the
        fetch_as_xarray method.


        Arguments:
            dims (iterable of strings): A list or other iterable of the labels
                for each dimension of the signals data. Most typically, this
                is just time, so the default is ('times',). If, for example,
                you have a time varying profile with, say, a radial dimension,
                you could pass ('times', 'radius'). The order is significant
                since, and in the case of MDSplus, it needs to match the way
                dim_of(0), dim_of(1),... are stored.

        Keyword Arguments:
            data_order (list): A list or other iterable of the labels for each dimension of
                the signals data. This is to be used when the dimension order fetched in
                MDSplus, dim(0),dim(1)... does not match the shape of the data stored.
                This list should match the order that the dimensions are stored in the actual data,
                and should be complementary of the dims parameter.

                Ex) MDSplus storage -> dim(0) = 'rho', dim(1) = 'time'
                    dims = ('rho','time')

                Data shape -> (time X rho)
                    data_order = (1,0) or ("time","rho")

        Returns:
            Signal: The signal object. This allows for chaining of method calls.
                eg signal.set_callback(func).set_dims(dims).fetch(shot)
        """
        try:
            self.dims = dims
            self.data_order = (
                self.dims
                if data_order is None
                else [
                    self.dims[dim] if isinstance(dim, int) else dim
                    for dim in data_order
                ]
            )
        except IndexError as exc:
            msg = (
                "Error: index used in data_order must refer to index in dims parameter. This caused "
                + exc
            )
            raise Exception(msg)

        return self


    @classmethod
    def _gather_accepts_pin(cls) -> bool:
        """Whether this signal's gather can be handed a version pin.

        Signals written before pinning declare ``gather(self, shot)``, and
        calling those with a keyword they do not accept is a TypeError --
        which is precisely what happened to toksearch_mast when the pin was
        first threaded through as a record.

        Cached per class in the class's own __dict__, so a subclass never
        inherits its parent's answer.
        """
        cached = cls.__dict__.get("_gather_pin_ok")
        if cached is None:
            params = inspect.signature(cls.gather).parameters
            cached = ("version" in params
                      or any(p.kind is inspect.Parameter.VAR_KEYWORD
                             for p in params.values()))
            cls._gather_pin_ok = cached
        return cached

    def fetch(self, shot: int, version=None, snapshot=None) -> dict:
        """Fetch the data for a shot, optionally pinned to a stored version

        ::

            sig.fetch(165920)
            sig.fetch(165920, version=2)
            sig.fetch(165920, snapshot="catalog_20260907T232802Z")

        A pin is a *locating* coordinate, like the shot itself: it says which
        bytes to read, not how to decode them. ``version`` pins one shot;
        ``snapshot`` resolves through that catalog rather than the newest, so
        one value reproduces a whole campaign.

        A pin is a guarantee. If it cannot be satisfied the fetch raises
        rather than quietly answering from another version -- including when
        the signal itself has no idea what a version is.

        Arguments:
            shot (int): The shot number to fetch the data for
            version (int): Pin this shot to a stored version.
            snapshot (str): Resolve through this catalog snapshot.

        Returns:
            dict: A dictionary containing the data fetched for the signal. The dictionary
                will contain a key 'data' with the data, and keys for each dimension of the
                data, with the values being the values of the dimensions. If the with_units
                attribute is True, the dictionary will also contain a key 'units' with the units
                of the data and dimensions.
        """

        SignalRegistry().register(self)

        with native_env(self.settings), _gc_disabled():
            if self._gather_accepts_pin():
                results = self.gather(shot, version=version, snapshot=snapshot)
            else:
                # A signal predating version pinning. Fetching is fine; being
                # ASKED to pin is not, because silently ignoring the pin is
                # exactly the failure pinning exists to prevent.
                if version is not None or snapshot is not None:
                    raise ValueError(
                        "{}.gather does not accept a version pin, so "
                        "version={!r} snapshot={!r} cannot be honoured for "
                        "shot {}. Its signature is gather(self, shot, "
                        "version=None, snapshot=None).".format(
                            type(self).__name__, version, snapshot, shot)
                    )
                results = self.gather(shot)

        if results and (self._callback is not None):
            results = self._callback(results)

        return results

    @abstractmethod
    def gather(self, shot: int, version=None, snapshot=None) -> dict:
        """Collect the data for a shot"""
        pass

    def fetch_as_xarray(self, shot: int, version=None, snapshot=None) -> xr.DataArray:
        """Fetch the data for a shot as an xarray DataArray object

        Returns a DataArray object with dimensions specified in the
        dims attribute of the Signal object.

        Arguments:
            shot (int): The shot number to fetch the data for

        Returns:
            xr.DataArray: An xarray DataArray object containing the data fetched for the signal,
                with dimensions specified in the dims attribute of the Signal object.
        """

        signal_as_dict = self.fetch(shot, version=version, snapshot=snapshot)
        d = signal_as_dict["data"]
        coords = {}
        units = signal_as_dict.get("units", {})

        for dim in self.data_order:
            if dim is None:
                msg = "Value stored in data_order paramete must be an int or str, cannot be None"
                raise Exception(msg)
            coords[dim] = signal_as_dict[dim]
        results = xr.DataArray(d, dims=self.data_order, coords=coords)
        for unit in units:
            if unit == "data":
                results.attrs = {
                    "units": units[unit]
                }  # different syntax for non-dimension data
            else:
                results[unit].attrs = {"units": units[unit]}

        return results


    @abstractmethod
    def cleanup_shot(self, shot):
        """Close down any per-shot resources needed to fetch data a shot

        For instance, if an mds datasource is being used, this will close
        the tree.
        """
        pass

    def cleanup_shot_key(self):
        """Identify the resource that cleanup_shot() acts on.

        SignalRegistry.cleanup_shot() sweeps every registered signal once per
        record. Signals that share a backing resource need only one of those
        calls between them -- several remote signals on one server share a
        single connection, and closeAllTrees() on it closes the trees for all
        of them. Returning equal keys lets the registry make the call once
        instead of once per signal, which on a remote connection is the
        difference between one network round trip per record and several.

        The default keys on the signal itself, so signals that share nothing,
        or that have not said what they share, keep being cleaned individually.
        """
        return id(self)

    @abstractmethod
    def cleanup(self):
        """Close down any resources that are shared amongst multiple shots.

        This typically means closing a network connection to a remote server.
        """
        pass


################################################################################
# SignalRegistry Class
################################################################################

class SignalRegistry:
    """Class to keep track of all signals used in a toksearch application

    This allows for easy cleanup of all signals (and associated resources).

    The class is implemented as a singleton per process, so that all signals are
    registered to the same instance, regardless of where they are
    instantiated in the code.

    This class will generally not be used directly, but will be used by the
    Signal class to register signals.
    """

    _instance = None
    _pid = None

    def __new__(cls) -> "SignalRegistry":
        """Create a new instance of the class if one does not already exist for this process

        Returns:
            SignalRegistry: The instance of the SignalRegistry class
        """
        # Get the current process ID
        current_pid = os.getpid()
        if cls._instance is None or cls._pid != current_pid:
            cls._instance = super(SignalRegistry, cls).__new__(cls)
            cls._pid = current_pid
            cls._instance.signals = set()  # set of Signal objects
        return cls._instance

    def register(self, signal: Signal):
        """Register a signal with the registry

        Arguments:
            signal (Signal): The signal to register
        """
        self.signals.add(signal)

    def cleanup(self):
        """Clean up all resources shared between shots for all registered signals"""
        for signal in self.signals:
            try:
                signal.cleanup()
            except Exception as e:
                print(f"Warning: failed to cleanup signal {signal}: {e}")
        self.reset()

    def cleanup_shot(self, shot: int):
        """Clean up all resources specific to a shot for all registered signals

        Arguments:
            shot (int): The shot number to clean up resources for
        """

        with _gc_disabled():
            cleaned = set()
            for signal in self.signals:
                key = signal.cleanup_shot_key()
                if key in cleaned:
                    continue
                cleaned.add(key)
                try:
                    signal.cleanup_shot(shot)
                except Exception as e:
                    print(
                        f"Warning: failed to cleanup signal {signal} for shot {shot}: {e}"
                    )

    def reset(self):
        """Reset the registry to an empty state"""
        self.signals = set()

    def __contains__(self, signal):
        return signal in self.signals
