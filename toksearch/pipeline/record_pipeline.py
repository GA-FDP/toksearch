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

"""
Module for processing sets of Record data in a series of steps

The principle abstraction is the Pipeline class, which provides a API for processing
data in a series of steps, including both predefined methods and arbitrary
user-defined functions.
"""

from __future__ import annotations

import warnings
import os
import copy
import importlib

# Apparently, python 3.9 changed how it deals with Iterable
try:
    from collections.abc import Iterable as CollectionIterable
except ImportError:
    from collections import Iterable as CollectionIterable

import numpy as np
import itertools
import xarray as xr
import multiprocessing
from typing import List, Optional, Callable, Union, Type, Iterable, TYPE_CHECKING


from ..utilities.utilities import (
    chunk_it,
    partition_it,
    capture_exception,
)

from .pipeline_funcs import (
    _map_single,
    _apply_operations,
    _SafeMap,
    _SafeFetch,
    _SafeFetchAsXarray,
    _PipelineKeep,
    _PipelineAlign,
    _PipelineWhere,
    _SafeWrite,
    _DeviceScope,
)

from .align import XarrayAligner

from ..record import Record, InvalidShotNumber
from ..record.record_set import RecordSet


from ..backend.multiprocessing import MultiprocessingRecordSet, MultiprocessingConfig
from ..backend.serial import SerialRecordSet

# Ray and Spark are heavy optional backends: Ray alone adds ~2.6s to
# `import toksearch` (via its jsonschema -> rfc3987 dependency chain), and
# pyspark ~0.3s. They are imported lazily inside compute_ray()/compute_spark()
# so the common serial/multiprocessing workflows don't pay that cost. These
# TYPE_CHECKING-only imports keep the method annotations resolvable for type
# checkers and IDEs without importing anything at runtime. Any method that
# uses one of these symbols at runtime must repeat the import locally in its
# body (see compute_ray/compute_spark).
if TYPE_CHECKING:
    from ..backend.ray import RayRecordSet, RayConfig
    from ..backend.spark import SparkRecordSet, ToksearchSparkConfig
    from pyspark.context import SparkContext

from .pipeline_source import PipelineSource

from ..device import DeviceSettings
from ..provenance.base import safe_call
from ..provenance.code import capture_code
from ..provenance.context import RunContext, SourceSpec, BackendSpec
from ..provenance.hashing import sha256_of
from ..provenance.software import ask_services, client_versions
from ..signal.store_catalog import VAR as _CATALOG_VAR
from ..signal.store_catalog import (
    load_snapshot,
    pin_run,
    pin_shards,
    pin_sql_snapshots,
    settle_sql_snapshots,
)


class MissingColumnName(Exception):
    pass


class Pipeline:
    """Pipeline class for processing data

    The Pipeline class is used to process data in a series of steps. The
    Pipeline class is designed to be used in a functional style, where
    operations are added to the pipeline in a linear fashion. The pipeline
    can then be applied to a set of Records objects. The pipeline can be applied
    in serial, using Ray, using Spark, or using multiprocessing, or using
    a custom backend. The results of the pipeline are stored in an object that
    is derived from a RecordSet, which is a list-like object that can be used
    to access the results of the pipeline.

    Methods:
        from_sql: Initialize a Pipeline using the results of an sql query
        from_catalog: Initialize a Pipeline pinned to a published catalog
        from_snapshot: Initialize a Pipeline replaying a saved snapshot file
        __init__: Initialize a Pipeline object
        fetch: Add a signal to be fetched by the pipeline
        fetch_dataset: Create an xarray dataset field in the record
        map: Apply a function to the records from of the previous step in the pipeline,
            modifying the record in place
        keep: Keep only the fields specified in the list
        align: Align an xarray dataset with a specified set of coordinates
            (typically times)
        write: Write one file per record from within the pipeline
        where: Apply a function to the records of the previous step in the pipeline,
            and keep the record if the result is truthy, remove it otherwise
        compute_shot: Run the pipeline for a single shot, returning a record object
        compute_record: Apply the pipeline to a record object
        compute: Apply the pipeline using a backend
        compute_serial: Apply the pipeline serially on the local host
        compute_ray: Apply the pipeline using Ray
        compute_spark: Apply the pipeline using Spark
        compute_multiprocessing: Apply the pipeline using multiprocessing

    """

    @classmethod
    def from_snapshot(cls, path, device: Optional[str] = None) -> "Pipeline":
        """Initialize a Pipeline replaying a saved snapshot file.

        A saved snapshot names the exact version of every shot and shard a
        run read, with the hashes that let a third party check them. This
        replays it: one record per shot, each carrying its `version`, with
        the file's catalog and shard versions pinned for the run.

        It needs no new resolution path. The whole mapping is known before
        the run starts, so the shots become ordinary per-record `version`
        pins -- B5's path, which already works on both transports and every
        compute backend.

        Arguments:
            path: a file written by `fdp snapshot save`, or lifted out of a
                CMF-recorded run's `inputs.json`.
            device: as for ``Pipeline``.

        Raises:
            SnapshotFileError: the file is missing, is not a snapshot, or
                names no shots. Refused rather than partially honoured --
                replaying half a snapshot reads data the citation does not
                describe.
            ValueError: `path` looks like a published catalog. That is
                `Pipeline.from_catalog`.

        Examples:
            ```python
            recs = Pipeline.from_snapshot("betan-2024.json").compute_ray()
            ```
        """
        doc = load_snapshot(path)
        pipe = cls([{"shot": e["shot"], "version": e["version"]}
                    for e in doc["shots"]], device=device)
        pipe._catalog = doc["catalog"]
        # Held on the pipeline and exported at compute time, beside the
        # catalog: a shard is resolved in the worker.
        pipe._shards = doc.get("shared", [])
        # fdp-snapshot/2: the SQL snapshots the run read, pinned at compute
        # time in place of settling the newest.
        pipe._sql_snapshots = dict(doc.get("sql_snapshots") or {})
        return pipe

    @classmethod
    def from_catalog(cls, catalog: Optional[str], parent,
                     device: Optional[str] = None) -> "Pipeline":
        """Initialize a Pipeline pinned to a published catalog

        Every store read the pipeline performs resolves through `snapshot`,
        on every backend, and the pin outranks FDP_STORE_CATALOG.

        Arguments:
            catalog: A published catalog, e.g. "catalog_20260907T232802Z".

                "latest" (or None) names nothing: the pipeline resolves and
                freezes the newest snapshot when it computes, and an ambient
                FDP_STORE_CATALOG still wins. That is so a script can take
                the snapshot as an argument and default it to the word,
                without special-casing it and without losing the pin.
            parent: As Pipeline.__init__ — shot numbers, dicts, Records, a
                RecordSet, or another Pipeline. The last of those is what
                lets this compose with from_sql.
            device: as for ``Pipeline``.

        Raises:
            CatalogConflict: at compute time, if FDP_STORE_CATALOG names a
                different catalog. A run cannot honour two pins.

        Examples:
            ```python
            pipe = Pipeline.from_catalog(
                "catalog_20260907T232802Z",
                Pipeline.from_sql(conn, query))
            ```

            Taking it from the command line, where the default is the word
            and `fdp run --snapshot X` still overrides it:

            ```python
            parser.add_argument("--catalog", default="latest")
            args = parser.parse_args()
            pipe = Pipeline.from_catalog(args.catalog, shots)
            ```
        """
        pipe = cls(parent, device=device)
        # Consumed at the boundary: the word is never carried, so it cannot
        # reach the environment as a pin value.
        if catalog and catalog.strip().lower() != "latest":
            pipe._catalog = catalog
        return pipe

    @classmethod
    def from_sql(
        cls,
        conn: "Connection",
        query: str,
        *query_params,
        device: Optional[str] = None,
    ) -> "Pipeline":
        '''
        Initialize a Pipeline using the results of an sql query

        Arguments:
            conn: A Connection object,
                compatible with the Python DB API. This can be, for example, from
                pyodbc, pymssql, sqlite, etc...
            query: A query string. At a minimum, the query must produce
                rows with the column "shot". The query cannot have columns
                "key" or "errors" as those are reserved words in a Pipeline.
                Additionally, if the query has any unnamed column a
                MissingColumnName exception will be raised.
            query_params (arbitrary type): Optional. Used to pass parameters
                into a query. The exact query syntax is db-dependent. For SQL
                server (used for the d3drdb), use either %d or %s as
                placeholders (it doesn't matter which). For sqlite, ? is
                used as the placeholder.
            device: as for ``Pipeline``.

        Examples:
            ```python
            from toksearch import Pipeline
            from toksearch.sql.mssql import connect_d3drdb

            # See documentation for connect_d3drdb for more details
            conn = connect_d3drdb()

            # Query without parameters
            query = "select shot from shots_type where shot_type = 'plasma'"
            pipe = Pipeline.from_sql(conn, query)

            # Query with parameters, limiting to shot numbers greater than a
            # threshold
            threshold = 180000
            query = """
                select shot
                from shots_type
                where shot_type = 'plasma' and shot > %d
                """
            pipe = Pipeline.from_sql(conn, query, threshold)
            ```
        '''

        cursor = conn.cursor()
        cursor.execute(query, query_params)

        desc = cursor.description
        column_names = [col[0] for col in desc]

        for col in column_names:
            if col == "":
                raise MissingColumnName("Cannot use anonymous field names")

        results = [dict(zip(column_names, row)) for row in cursor.fetchall()]

        pipeline = cls(results, device=device)
        pipeline._sql_source = {"query": query, "params": tuple(query_params)}
        return pipeline

    def __init__(
        self,
        parent: Union[
            Iterable[Union[int, dict, Record]], "Pipeline", RecordSet, PipelineSource
        ],
        device: Optional[str] = None,
    ):
        """
        Instantiate a Pipeline object

        Arguments:
            parent: The parent object. This can be an Iterable, a Pipeline, a
                RecordSet, or a PipelineSource.

                If parent is an Iterable, then the elements of the Iterable
                must be one of three types:
                    1) A integer shot number
                    2) A dictionary containing at least the field "shot"
                       (and not the fields "key" or "errors")
                    3) A Record object.

                If the parent is another Pipeline, then the newly constructed
                Pipeline will act as a continuation of the parent.

                The parent can also be a PipelineSource, although typically this
                is handled internally.
            device: The device this pipeline's shots belong to, by its fdp
                name (e.g. 'cmod'). If None, the device of the first fetched
                signal bound to one (e.g. PtDataSignal is d3d's), else the
                default device. Shot numbers only mean something within one
                device, so a pipeline reads one device; a continuation
                inherits whatever its parent settled and cannot name a
                different one.
        """

        if isinstance(parent, Pipeline):
            self.parent = parent.parent
            self.do_shot_cleanups = parent.do_shot_cleanups
            self.do_cleanups = parent.do_cleanups
            self._operations = parent._operations.copy()

        else:
            if isinstance(parent, RecordSet):
                pass
            elif isinstance(parent, CollectionIterable):
                parent = PipelineSource(parent)

            self.parent = parent
            self.do_shot_cleanups = False
            self.do_cleanups = False
            self._operations = []

        # Propagate through pipeline chaining; a RecordSet or shot-list parent
        # has no query behind it.
        self._sql_source = (
            getattr(parent, "_sql_source", None)
            if isinstance(parent, Pipeline)
            else None
        )

        # Same shape, and for a sharper reason: a pin that quietly stopped
        # applying when a pipeline was extended would be a guarantee silently
        # withdrawn. Assigned outside the branch so neither arm can forget it.
        self._catalog = (
            getattr(parent, "_catalog", None)
            if isinstance(parent, Pipeline)
            else None
        )
        self._shards = (
            getattr(parent, "_shards", None)
            if isinstance(parent, Pipeline)
            else None
        )
        self._sql_snapshots = dict(
            getattr(parent, "_sql_snapshots", None) or {}
            if isinstance(parent, Pipeline)
            else {}
        )

        # The device: named by device=, else by the first signal bound to
        # one, else the default device. Settled once; a continuation
        # inherits what its parent had settled.
        self._device = getattr(parent, "_device", None) if isinstance(parent, Pipeline) else None
        self._device_settings = (getattr(parent, "_device_settings", None)
                                 if isinstance(parent, Pipeline) else None)
        if device is not None:
            self._settle(device, "Pipeline(..., device={!r})".format(device))

    def fetch(self, name: str, signal: "Signal"):
        """Add a signal to be fetched by the pipeline

        Appends a field (name) to the record being processed by the pipeline

        Arguments:
            name: The name of the field to add to the record that will contain
                the signal data, dimensions units (if applicable)
            signal: The signal to fetch. Must be an object that implements the
                Signal interface.
        """
        self._append_operation(_SafeFetch(name, self._bind(signal)))

    def fetch_dataset(self, name, signals, append=True):
        """
        Create an xarray dataset field called name in the record.

        signal_dict is a dict of the form name: signal. Each key in
        signal_dict will become the name of a data var in the resulting
        dataset.


        If the append keyword is set to True, then if name exists, it
        will be appended to. Otherwise, a new field is created (and
        any existing data in that field will be lost).
        """

        for signame, signal in signals.items():
            f = _SafeFetchAsXarray(name, signame, self._bind(signal), append)
            self._append_operation(f)

    def map(self, func):
        """Apply func to result of the previous step in the pipeline.

        func modifies the record in place. The return value is ignored.

        Arguments:
            func: A callable of the form func(record) -> None.
                  Modify record fields directly (e.g. rec['key'] = value).
        """
        f = _SafeMap(func)
        self._append_operation(f)

    def keep(self, fields: List[str]):
        """Keep only the specified fields in the record

        Arguments:
            fields: List of fields to keep
        """
        self.map(_PipelineKeep(fields))

    def align(
        self,
        ds_name: str,
        align_with: Union[str, List, np.ndarray, Callable, float],
        dim: str = "times",
        method: str = "pad",
        extrapolate: bool = True,
        interp_kwargs: Optional[dict] = None,
    ):
        """Align an xarray dataset with a specified set of coordinates

        Arguments:
            ds_name: Name of the dataset in the record
            align_with: The coordinates to align with. This can be a string
                (which will be interpreted as a field in the dataset), a list
                (which will be interpreted as a list of values), a numpy array,
                a callable (which will be called with the dataset and the dim
                as arguments), or a numeric value (which will be interpreted as
                a sample period).
            dim: The dimension to align along. Default is 'times'
            method: The method to use for alignment. Default is 'pad', which
                zero-order holds the data. Other options include 'linear' and
                'cubic'.
            extrapolate: Whether to fill coordinates outside a signal's own
                range, from its first to its last non-NaN sample. Default is
                True. With False those points are NaN, for 'pad' as well as
                for the interpolating methods.
            interp_kwargs: Dict of eyword arguments to pass to the interpolation
                function provided by xarray. Default is None.

        """
        aligner = XarrayAligner(
            align_with,
            dim=dim,
            method=method,
            extrapolate=extrapolate,
            interp_kwargs=interp_kwargs,
        )

        self.map(_PipelineAlign(ds_name, aligner))

    def write(
        self,
        directory: str,
        field: Optional[str] = None,
        fields: Optional[List[str]] = None,
        fmt: Optional[str] = None,
        name: Optional[Callable] = None,
        track: str = "directory",
        exist_ok: bool = False,
        path_field: str = "output_path",
        on_error: str = "skip",
    ):
        """Write one file per record, in the worker that produced it.

        This is the recommended way to get data out of a pipeline. Writing per
        shot in the workers is both faster and more honest than concatenating
        on the driver: concatenation is a transformation, and it deserves its
        own stage rather than hiding inside a writer.

        Read the results back with ``xarray.open_mfdataset(directory +
        '/*.nc')`` where ``dask`` is installed. Without it, open per file::

            import glob, xarray as xr
            ds = xr.concat(
                [xr.open_dataset(f) for f in sorted(glob.glob('out/*.nc'))],
                dim='shot',
            )

        Without ``netCDF4``/``h5netcdf``, xarray writes NetCDF3 via scipy,
        which has no int64 -- integer coordinates read back as int32.

        Two forms:

        **Declarative** -- pass ``field`` or ``fields``. The operation is
        appended immediately and None is returned::

            pipeline.write('out/peaks', field='ds', fmt='netcdf')

        **Decorator** -- pass neither. A decorator is returned; applying it to
        a function appends the operation and gives the function back
        unchanged::

            @pipeline.write('out/peaks', fmt='netcdf')
            def shot_file(rec):
                return rec['ds']

        A two-argument function takes ``(record, path)``, writes the file
        itself, and returns the path it wrote.

        Arguments:
            directory: Output directory. Created if absent.
            field: Single record field to write.
            fields: Several record fields, merged with ``xarray.merge``.
            fmt: Format name ('netcdf', 'parquet', 'npy', 'npz', 'json').
                Inferred from the object's type when omitted.
            name: Callable ``(record) -> str`` producing the basename without
                extension. Defaults to the shot number.
            track: Provenance granularity. 'directory' (default) records the
                whole directory as one artifact; 'file' records one artifact
                per shot.
            exist_ok: Allow writing into a non-empty directory. Off by
                default: two runs interleaving into one directory silently
                corrupt the directory's content hash, and ``flock`` is not
                cross-client on BeeGFS so nothing else prevents it.
            path_field: Record field that receives the written path.
            on_error: What to do with a record that already carries an error
                from an earlier operation. 'skip' (default) writes no file for
                it, so the output directory -- and the provenance hash over it
                -- covers exactly the shots that completed. 'write' writes
                anyway, which means the file may be missing whatever a failed
                stage was supposed to add.

        Returns:
            None in declarative form, a decorator in decorator form.
        """
        if track not in ("directory", "file"):
            raise ValueError(
                f"track must be 'directory' or 'file', got {track!r}"
            )

        if on_error not in ("skip", "write"):
            raise ValueError(
                f"on_error must be 'skip' or 'write', got {on_error!r}"
            )

        if not exist_ok and os.path.isdir(directory) and os.listdir(directory):
            raise ValueError(
                f"Output directory {directory!r} is not empty. Writing into "
                f"it would mix this run's output with existing files and "
                f"corrupt the directory's provenance hash. Use a fresh "
                f"directory, or pass exist_ok=True if you are certain."
            )

        def _append(func=None):
            self._append_operation(
                _SafeWrite(
                    directory,
                    field=field,
                    fields=fields,
                    fmt=fmt,
                    func=func,
                    name=name,
                    track=track,
                    path_field=path_field,
                    on_error=on_error,
                )
            )

        if field is not None or fields:
            _append()
            return None

        def decorator(func):
            _append(func)
            return func

        return decorator

    def where(self, func):
        """
        Apply a func to result in the previous step in the pipeline. If
        the result of the func is truthy, then keep the record in the pipeline.
        Otherwise, purge the record from the pipeline.

        func must be of the form func(record) -> Truth-like value
        """
        self._append_operation(_PipelineWhere(func))

    def compute_shot(self, shot):
        """Run the pipeline for a single shot, returning a record object

        Note that an empty record object is first created, and the acted on
        by the pipeline. If there are prerequiste fields in the record, then the
        method compute_record should be used to pass a record object directly to
        the pipeline.
        """
        record = Record(shot)
        return self.compute_record(record)

    def compute_record(self, record):
        """Apply the pipeline to a record object"""
        return _map_single(record, self._scoped_operations())
        # return self._map_single_shot(record)

    def compute(
        self,
        recordset_cls: Type[RecordSet],
        config: Optional[object] = None,
        provenance: Optional[object] = None,
    ) -> RecordSet:
        """Apply the pipeline using a backend defined by recordset_cls

        Arguments:
            recordset_cls: The class of the RecordSet to use. This should be a subclass
                of RecordSet.
            config: Configuration object for the backend RecordSet (e.g. RayConfig if
                using Ray, MultiprocessingConfig if using multiprocessing, etc.)
            provenance: Optional Provenance backend. When given, the run is
                described and recorded. Backend failures are warnings, never
                exceptions -- see toksearch.provenance.safe_call.

        Returns:
            RecordSet: The record set
        """
        # Unconditional, and before create_recordset: the correctness fix
        # cannot be contingent on opting into provenance recording, and the
        # worker disagreement can only be fixed before any worker exists.
        # The default device pins the plain FDP_STORE_CATALOG, as always;
        # another device pins its own (P2).
        settings = self._settings
        catalog = pin_run(self._catalog,
                          settings=None if settings.is_default() else settings)
        pin_shards(self._shards)
        # A replay pins the SQL snapshots its file names; any other run
        # settles what is in force now, so workers that connect agree and
        # the provenance record names it even if the driver never connected.
        # If pin_sql_snapshots raises, FDP_STORE_CATALOG stays exported from
        # pin_run above; the run fails anyway, and one catalog per process
        # is the rule regardless.
        sql = (pin_sql_snapshots(self._sql_snapshots) if self._sql_snapshots
               else settle_sql_snapshots())
        self._warn_uncovered_trees()

        ctx = None
        if provenance is not None:
            software = {"client": client_versions(), "services": {}}
            ask_services(software, self._operations, settings, "start")
            ctx = self._run_context(recordset_cls, config, catalog,
                                    sql_snapshots=sql, software=software)
            safe_call(provenance, "on_compute_start", ctx)

        if isinstance(self.parent, RecordSet):
            initial_result = self.parent
        else:
            initial_result = self.parent.create_recordset(recordset_cls, config=config)

        result = initial_result.map(*self._scoped_operations(settings, catalog))

        if provenance is not None:
            if result.eager:
                ask_services(software, self._operations, settings, "end")
            result.provenance = provenance
            result.run_id = getattr(provenance, "run_id", None)
            safe_call(provenance, "on_compute_end", ctx, result)

        return result

    ####################### SERIAL ######################

    def compute_serial(self, provenance: Optional[object] = None):
        """Apply the pipeline serially on the local host

        Arguments:
            provenance: Optional Provenance backend. See Pipeline.compute.

        Returns a SerialRecordSet object
        """
        return self.compute(SerialRecordSet, provenance=provenance)

    ####################### RAY  ######################

    def compute_ray(
        self,
        numparts: Optional[int] = None,
        batch_size: Optional[int] = None,
        verbose: bool = True,
        placement_group_func: Optional[Callable] = None,
        memory_per_shot: Optional[int] = None,
        provenance: Optional[object] = None,
        **ray_init_kwargs,
    ) -> RayRecordSet:
        """Apply the pipeline using Ray

        Arguments:
            numparts: The number of partitions to use when mapping. If not provided, the
                number of partitions will equal the number of records in the pipeline.
            batch_size: The number of elements to process in each batch. Defaults to
                the number of records in the pipeline.
            verbose: Whether to print verbose output. Default is True.
            placement_group_func: A function that returns a placement group. See the ray docs
                for more information on placement groups.
            memory_per_shot: Memory to allocate to each shot in bytes. If not provided, there
                is no limit.
            provenance: Optional Provenance backend. See Pipeline.compute.

        Other Arguments:
            **ray_init_kwargs: Keyword arguments to pass to ray.init

        Returns:
            RayRecordSet: The record set
        """
        from ..backend.ray import RayRecordSet, RayConfig

        config = RayConfig(
            numparts=numparts,
            placement_group_func=placement_group_func,
            memory_per_task=memory_per_shot,
            **ray_init_kwargs,
        )

        return self.compute(RayRecordSet, config=config, provenance=provenance)

    ####################### SPARK  ######################
    def compute_spark(
        self,
        sc: Optional[SparkContext] = None,
        numparts: Optional[int] = None,
        cache: bool = False,
        provenance: Optional[object] = None,
    ) -> SparkRecordSet:
        """Apply the pipeline using Spark

        Arguments:
            sc: SparkContext to use. If not provided, a default SparkContext will be created.
        numparts: Number of partitions to use. If not provided, defaults to the number of records.
                will be used.
            cache: Whether to cache the RDD. Default is False.
            provenance: Optional Provenance backend. See Pipeline.compute.

        Returns:
            SparkRecordSet: The record set
        """
        from ..backend.spark import SparkRecordSet, ToksearchSparkConfig

        config = ToksearchSparkConfig(sc=sc, numparts=numparts, cache=cache)
        return self.compute(SparkRecordSet, config=config, provenance=provenance)

    ####################### MULTIPROCESSING  ######################
    def compute_multiprocessing(
        self,
        num_workers: Optional[int] = None,
        batch_size: Union[str, int] = "auto",
        provenance: Optional[object] = None,
    ) -> MultiprocessingRecordSet:
        """Apply the pipeline using multiprocessing

        Arguments:
            num_workers: The number of workers to use for parallel processing.
                If set to None (the default), half the number of CPUs on the machine will be used.
            batch_size: The batch size to use for parallel processing, passed to joblib.Parallel.
                Defaults to "auto".
            provenance: Optional Provenance backend. See Pipeline.compute.

        Returns:
            MultiprocessingRecordSet: The record set
        """
        config = MultiprocessingConfig(num_workers=num_workers, batch_size=batch_size)
        return self.compute(MultiprocessingRecordSet, config=config, provenance=provenance)

    ####################### Private methods ######################

    def _append_operation(self, func):
        self._operations.append(func)

    @property
    def _settings(self):
        """The settings this pipeline's reads use: its device's, or, while
        nothing has named one, the default device's."""
        if self._device_settings is not None:
            return self._device_settings
        return DeviceSettings.for_default()

    def _settle(self, device, by):
        """Make *device* this pipeline's device. *by* names what asked.

        Signals fetched before it settled are rebound to it, so every fetch
        reads the same device whatever the order.
        """
        if self._device is not None:
            if device != self._device:
                raise ValueError(
                    "{} reads {!r}, and this pipeline (or the one it continues) "
                    "reads {!r}. A pipeline "
                    "reads one device; use a separate "
                    "Pipeline(..., device={!r}) for it.".format(
                        by, device, self._device, device))
            return
        settings = DeviceSettings.for_device(device)
        self._device = device
        self._device_settings = settings
        self._operations = [_rebound(op, settings) for op in self._operations]

    def _bind(self, signal):
        """*signal* as this pipeline will read it.

        A signal bound to a device settles this pipeline on it, or is refused
        if the pipeline already reads another. A signal with no device takes
        the pipeline's, now or when it settles.
        """
        bound_to = getattr(signal, "device", None)
        if bound_to is not None:
            self._settle(bound_to, type(signal).__name__)
        if self._device_settings is None:
            return signal
        bind = getattr(signal, "bind", None)
        return signal if bind is None else bind(self._device_settings)

    def _scoped_operations(self, settings=None, catalog=None):
        """The operations a backend runs, wrapped in the device's scope with
        the run's catalog. `DEFAULT` (no device known) runs them as they are."""
        settings = self._settings if settings is None else settings
        if settings.device is None:
            return list(self._operations)
        settings = settings.with_values(**{_CATALOG_VAR: catalog})
        return [_DeviceScope(settings, self._operations)]

    def _source_spec(self) -> SourceSpec:
        """Describe where this pipeline's records come from."""
        if self._sql_source is not None:
            return SourceSpec(
                kind="sql",
                query=self._sql_source["query"],
                params=self._sql_source["params"],
                hash=sha256_of(self._sql_source),
            )

        if isinstance(self.parent, RecordSet):
            return SourceSpec(kind="recordset", count=len(self.parent))

        records = getattr(self.parent, "_records", None)
        if records is None:
            return SourceSpec(kind="unknown")

        shots = sorted(rec.shot for rec in records)
        return SourceSpec(kind="shotlist", count=len(shots), hash=sha256_of(shots))

    def _warn_uncovered_trees(self) -> None:
        """Say which trees this replay is NOT pinning.

        A saved snapshot naming some shards looks better protected than one
        naming none, and `fdp snapshot save` cannot know which trees a later
        run will open. Here, at compute time, both are known: the snapshot's
        shards and the trees the pipeline's signals will read.

        An uncovered tree still resolves -- through whatever catalog is
        current -- so this is a warning and not an error. What it must not be
        is silence: the run is then reproducible for the measurement and not
        for what it means, and nothing says so.
        """
        if self._shards is None:
            return                      # not replaying a snapshot

        try:
            from ..signal.store_path import shard_key
        except ImportError:
            return

        shots = self._shots()
        if not shots:
            return

        trees = set()
        for op in self._operations:
            spec = op.spec() if hasattr(op, "spec") else None
            if spec is None or spec.op not in ("fetch", "fetch_dataset"):
                continue
            fields = (spec.detail.get("signal") or {}).get("fields") or {}
            if fields.get("treename"):
                trees.add(fields["treename"])
        if not trees:
            return

        covered = {e["shard"] for e in self._shards}
        uncovered = sorted({t for t in trees
                            if any(shard_key(t, s) not in covered
                                   for s in shots)})
        if not uncovered:
            return

        warnings.warn(
            "this saved snapshot does not name the shared shards for "
            "{}. Those trees' model data will resolve through the catalog "
            "the snapshot names ({}), not through the snapshot -- so this "
            "replay is pinned for the measurements and not for the "
            "instrument description, and stops being reproducible when that "
            "catalog is pruned. Rebuild with `--tree {}`.".format(
                ", ".join(uncovered), self._catalog or "unset",
                ",".join(uncovered)),
            stacklevel=3)

    def _shots(self):
        """The shots this run will read, sorted, or None if not knowable.

        `_source_spec` already computes this and keeps only its hash, which
        cannot be turned back into a list.
        """
        records = getattr(self.parent, "_records", None)
        if records is None:
            return None
        try:
            return tuple(sorted(rec.shot for rec in records))
        except (AttributeError, TypeError):
            return None

    def _run_context(
        self, recordset_cls, config, catalog=None, sql_snapshots=None,
        software=None,
    ) -> RunContext:
        """Derive the full description of the run about to happen."""
        op_specs = tuple(
            op.spec() for op in self._operations if hasattr(op, "spec")
        )

        signals = {}
        for spec in op_specs:
            if spec.op == "fetch":
                signals[spec.detail["name"]] = spec.detail["signal"]
            elif spec.op == "fetch_dataset":
                key = f"{spec.detail['ds_name']}.{spec.detail['signame']}"
                signals[key] = spec.detail["signal"]

        config_dict = {}
        if config is not None:
            config_dict = {
                k: v for k, v in vars(config).items() if not k.startswith("_")
            }

        store = {"catalog": catalog} if catalog else None
        if sql_snapshots:
            store = dict(store or {}, sql_snapshots=dict(sql_snapshots))

        return RunContext(
            source=self._source_spec(),
            ops=op_specs,
            signals=signals,
            backend=BackendSpec(kind=recordset_cls.__name__, config=config_dict),
            code=capture_code(),
            device=self._device or self._settings.device or self._device_hint(signals),
            parent_run=getattr(self.parent, "run_id", None),
            store=store,
            shots=self._shots(),
            software=software,
        )

    @staticmethod
    def _device_hint(signals) -> Optional[str]:
        """Best-effort device name, from the modules the signals came from."""
        modules = {s.get("module", "") or "" for s in signals.values()}
        if any(m.startswith("toksearch_d3d") for m in modules):
            return "d3d"
        if any(m.startswith("toksearch_mast") for m in modules):
            return "mast"
        return None


def _rebound(op, settings):
    """*op* reading *settings*' device: a copy if it fetches a signal."""
    signal = getattr(op, "signal", None)
    bind = getattr(signal, "bind", None)
    if bind is None:
        return op
    bound = bind(settings)
    if bound is signal:
        return op
    op = copy.copy(op)
    op.signal = bound
    return op
