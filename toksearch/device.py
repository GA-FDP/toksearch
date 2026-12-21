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
"""Which device a read is for.

`fdp run` exports every installed device's settings as
``FDP_DEV_<DEV>_<VAR>`` and gives only the default device the raw names
(``default_tree_path``, ``BEARER_TOKEN``, ...). A pipeline for another device
snapshots that device's settings once, in the driver, and carries them to its
workers pickled with the pipeline. Its token is never in the snapshot: each
scope reads it in the worker, from the environment or from ``~/.fdp``.
"""

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Optional, Tuple

from fdp_schema.devenv import (
    DEFAULT_VAR,
    PREFIX,
    TOKEN,
    device_env,
    env_prefix,
    expired_jwt,
    stored_token,
)

#: The run's catalog pin. Not part of a snapshot: Pipeline.compute settles it
#: and adds it with DeviceSettings.with_values.
CATALOG = "FDP_STORE_CATALOG"


class UnknownDevice(LookupError):
    """No ``FDP_DEV_<DEV>_*`` settings for a device that was named."""


@dataclass(frozen=True)
class DeviceSettings:
    """One device's settings, as a pipeline's workers will see them.

    ``device`` None is the default device: ``get`` then reads the live
    environment, exactly as toksearch always has. A named device reads only
    its snapshot. ``values`` is a sorted tuple of pairs so the object pickles
    and compares by value.
    """

    device: Optional[str] = None
    values: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self):
        object.__setattr__(
            self, "values",
            tuple(sorted((str(k), str(v)) for k, v in self.values)))

    @classmethod
    def resolve(cls, device=None, env=None) -> "DeviceSettings":
        """The settings of *device* from *env* (default ``os.environ``).

        None gives `DEFAULT`. A named device gets its ``FDP_DEV_<DEV>_*``
        values, without the token and the catalog pin. Raises `UnknownDevice`
        if there are none.
        """
        if device is None:
            return DEFAULT
        env = os.environ if env is None else env
        vals = device_env(device, env)
        vals.pop(TOKEN, None)
        vals.pop(CATALOG, None)
        if not vals:
            raise UnknownDevice(
                "no {}* settings: is the {} device package installed, and is "
                "this running under `fdp run`?".format(env_prefix(device), device))
        return cls(device, tuple(sorted(vals.items())))

    def get(self, name, env=None) -> Optional[str]:
        if self.device is None:
            return (os.environ if env is None else env).get(name)
        return dict(self.values).get(name)

    def with_values(self, **extra) -> "DeviceSettings":
        """A copy with *extra* added; empty values are skipped.

        The token is never part of the settings, and the default device has
        no snapshot to add to: both raise.
        """
        if TOKEN in extra:
            raise ValueError("a token is never stored in DeviceSettings")
        if self.device is None:
            raise ValueError("the default device reads the live environment")
        extra = {k: v for k, v in extra.items() if v}
        if not extra:
            return self
        merged = dict(self.values)
        merged.update(extra)
        return replace(self, values=tuple(sorted(merged.items())))

    def token(self, env=None, home=None) -> Optional[str]:
        """This device's bearer token now, or None. Read where it is used.

        A named device: ``FDP_DEV_<DEV>_BEARER_TOKEN``, then the raw
        ``BEARER_TOKEN`` if ``FDP_DEFAULT_DEVICE`` names this device or no
        device at all. The default device: the raw ``BEARER_TOKEN``. An
        expired JWT is skipped; an opaque token is used as given. Last, the
        device's ``fdp login`` cache or ``~/.fdp/token`` (the default device
        with no ``FDP_DEFAULT_DEVICE`` reads only ``~/.fdp/token``).
        """
        env = os.environ if env is None else env
        default = env.get(DEFAULT_VAR, "").strip()
        if self.device is None:
            names = [TOKEN]
            stored_for = default or None
        else:
            names = [env_prefix(self.device) + TOKEN]
            if not default or env_prefix(default) == env_prefix(self.device):
                names.append(TOKEN)
            stored_for = self.device
        for name in names:
            tok = env.get(name, "").strip()
            if tok and not expired_jwt(tok):
                return tok
        return stored_token(stored_for, home=home)


DEFAULT = DeviceSettings()


# One process-wide lock: os.environ is process-wide. Reentrant, so a signal's
# own scope inside its record's scope does not deadlock.
_LOCK = threading.RLock()


def _fresh_lock():
    global _LOCK
    _LOCK = threading.RLock()


# A child forked while another thread held the lock would otherwise inherit it
# held forever. _ACTIVE is kept: the child still has the scope's environment.
os.register_at_fork(after_in_child=_fresh_lock)

# The named devices whose scopes this process is inside, outermost first.
_ACTIVE = []

_ALWAYS_MANAGED = frozenset({"MDS_PATH", TOKEN, CATALOG})


def _managed(name):
    # Lowercase "_path" only: MDSplus tree variables are lowercase, and an
    # uppercase match would catch LD_LIBRARY_PATH and the like. FDP_DEV_*
    # names are where the settings come from and must survive every scope.
    if name.startswith(PREFIX):
        return False
    return name.endswith("_path") or name in _ALWAYS_MANAGED


def _check_nested(outer, inner):
    if outer.device != inner.device:
        raise RuntimeError(
            "a {!r} read inside a {!r} scope; a pipeline reads one "
            "device".format(inner.device, outer.device))
    a, b = outer.get(CATALOG), inner.get(CATALOG)
    if a and b and a != b:
        raise RuntimeError(
            "a {!r} scope pinned to catalog {!r} inside one pinned to "
            "{!r}".format(inner.device, b, a))


@contextmanager
def native_env(settings):
    """Show the native libraries *settings*' device for the duration.

    MDSplus re-reads ``default_tree_path``, ``<tree>_path`` and the token on
    every open, mdsip-fdp reads the token when it dials, and ptdata's
    StoreIndex reads ``FDP_STORE_CATALOG`` when it is built. For a named
    device those names are set from its settings, any of them the device
    does not supply are removed (d3d's ``efit01_path`` must not reach a
    C-Mod open), and all are restored exactly on exit. Only lowercase
    ``*_path`` names are managed, never uppercase ``*_PATH`` system
    variables, and never the ``FDP_DEV_*`` names the settings come from.

    Held under a process-wide lock. A nested scope for the same device does
    nothing (it raises if both pin different catalogs), also from a thread
    started inside the outer scope; one for another device raises, because
    a pipeline reads one device.

    The default device changes nothing and takes no lock, so a process
    should not read the default device from one thread while another
    thread holds a named scope.
    """
    if settings.device is None:
        yield
        return
    # Unlocked read: an entry for this device was pushed by a scope that
    # outlives the threads it started, so it cannot vanish under them.
    if _ACTIVE and _ACTIVE[-1].device == settings.device:
        _check_nested(_ACTIVE[-1], settings)
        yield
        return
    with _LOCK:
        if _ACTIVE:
            _check_nested(_ACTIVE[-1], settings)
            yield
            return
        want = {k: v for k, v in settings.values if _managed(k)}
        token = settings.token()
        if token:
            want[TOKEN] = token
        drop = ({k for k in os.environ if _managed(k)} | _ALWAYS_MANAGED) - set(want)
        saved = {k: os.environ.get(k) for k in set(want) | drop}
        _ACTIVE.append(settings)
        try:
            for k in drop:
                os.environ.pop(k, None)
            os.environ.update(want)
            yield
        finally:
            _ACTIVE.pop()
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
