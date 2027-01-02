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

import atexit
import os

from dataclasses import dataclass
from typing import Optional, List, Union
from joblib import Parallel, delayed

from ...record.record_set import RecordSet
from ...record import Record
from ...pipeline.pipeline_funcs import _map_single, _map_multiple
from ...signal.signal import SignalRegistry


DEFAULT_NUM_WORKERS = max(os.cpu_count() // 2, 1)

_cleanup_registered = False


def _cleanup_signals():
    """Release whatever signals this process still has registered.

    Best effort: this runs during interpreter shutdown, where raising would
    do nothing but add noise on the way out.
    """
    try:
        SignalRegistry().cleanup()
    except Exception:
        pass


def _register_cleanup():
    """Arrange for signal cleanup to run once, when this process exits.

    Signal.cleanup() releases what is shared between shots -- for a remote
    MDSplus signal, the server connection. joblib offers no end-of-work hook
    inside a worker, and cleanup() must not be called per record or per batch:
    loky reuses a worker, and its connection, across batches and across whole
    pipeline runs, so disconnecting at either boundary would trade a large
    reconnect cost for nothing.

    Process exit is the last moment those resources are still ours to release,
    and loky shuts its workers down cleanly rather than killing them, so an
    atexit handler registered here does run. Without this, nothing in a worker
    ever called cleanup() and the connection was simply dropped when the
    process died.
    """
    global _cleanup_registered
    if not _cleanup_registered:
        _cleanup_registered = True
        atexit.register(_cleanup_signals)


class _Mapper:
    def __init__(self, operations):
        self.operations = operations

    def __call__(self, record):
        _register_cleanup()

        # joblib unpickles a fresh copy of the operations -- and so fresh Signal
        # objects -- for every batch it dispatches. Signals register themselves
        # with the process-global SignalRegistry when fetched, and
        # cleanup_shot() sweeps everything the registry holds once per record.
        # Without this reset the registry gains a set of signals per batch for
        # the life of the worker, so the per-record sweep grows without bound.
        # Where cleanup_shot() is a network round trip (MdsRemoteSignal issues
        # closeAllTrees) that makes a run cost quadratic in the shot count.
        #
        # Resetting scopes the registry to the record being mapped, matching the
        # scoping _map_multiple gets from its trailing cleanup(). reset() only
        # drops references; it does not call Signal.cleanup(), so shared
        # resources like the MdsConnectionRegistry connection survive and are
        # still reused from record to record.
        SignalRegistry().reset()
        return _map_single(record, self.operations)


@dataclass
class MultiprocessingConfig:
    """ Configuration for the multiprocessing backend

    Arguments:
        num_workers: The number of workers to use for parallel processing.
            If set to None (the default), half the number of CPUs on the machine will be used.
        batch_size: The batch size to use for parallel processing, passed to joblib.Parallel.
            Defaults to "auto".
    """
    num_workers: Optional[int] = None
    batch_size: Union[str, int] = "auto"


class MultiprocessingRecordSet(RecordSet):
    eager = True

    @classmethod
    def from_records(cls, records: List[Record], config: Optional[MultiprocessingConfig] = None) -> "MultiprocessingRecordSet":
        """ Create a MultiprocessingRecordSet from a list of records

        Arguments:
            records: The records to create the record set from
            config: The configuration for the multiprocessing backend

        Returns:
            MultiprocessingRecordSet: The record set

        """
        return cls(records, config=config)

    def __init__(self, records: List[Record], config: Optional[MultiprocessingConfig] = None):
        self.config = config or MultiprocessingConfig()
        self.records = records

    def map(self, *operations):
        num_workers = self.config.num_workers or DEFAULT_NUM_WORKERS
        batch_size = self.config.batch_size

        # Use joblib to parallelize the mapping
        # Just shutdown the pool after we're done
        with Parallel(n_jobs=num_workers, batch_size=batch_size) as parallel:
            updated_records = parallel(
                delayed(_Mapper(operations))(record) for record in self.records
            )

        # Consolidate the results by just calling empty operations on the updated records
        updated_records = _map_multiple(updated_records, [])

        return self.__class__(updated_records, config=self.config)

    def __getitem__(self, index):
        return self.records[index]

    def __iter__(self):
        for x in self.records:
            yield x

    def __len__(self):
        return len(self.records)

    def cleanup(self):
        pass
