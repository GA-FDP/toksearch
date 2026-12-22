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
from dataclasses import dataclass, field, replace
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


def _plain_is(device, env):
    """Whether the plain names (``BEARER_TOKEN``, ``default_tree_path``, ...)
    are *device*'s: it is the default device, or no default is named."""
    default = env.get(DEFAULT_VAR, "").strip()
    return not default or env_prefix(default) == env_prefix(device)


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

    @classmethod
    def for_device(cls, device, env=None) -> "DeviceSettings":
        """The settings a read of *device* uses.

        Its ``FDP_DEV_<DEV>_*`` snapshot when there is one. Without one, the
        plain environment (`DEFAULT`) when the plain names are this device's,
        so a script run outside `fdp run`, on its own exports, keeps working.
        Otherwise `UnknownDevice`. None is `DEFAULT`.
        """
        env = os.environ if env is None else env
        try:
            return cls.resolve(device, env)
        except UnknownDevice:
            if _plain_is(device, env):
                return DEFAULT
            raise

    @classmethod
    def for_default(cls, env=None) -> "DeviceSettings":
        """The default device's settings (``FDP_DEFAULT_DEVICE``), or
        `DEFAULT` when no default is named."""
        env = os.environ if env is None else env
        name = env.get(DEFAULT_VAR, "").strip()
        return cls.for_device(name, env) if name else DEFAULT

    def is_default(self, env=None) -> bool:
        """Whether the plain names are this device's (see `for_device`)."""
        if self.device is None:
            return True
        return _plain_is(self.device, os.environ if env is None else env)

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
            if _plain_is(self.device, env):
                names.append(TOKEN)
            stored_for = self.device
        for name in names:
            tok = env.get(name, "").strip()
            if tok and not expired_jwt(tok):
                return tok
        return stored_token(stored_for, home=home)


DEFAULT = DeviceSettings()


_ALWAYS_MANAGED = frozenset({"MDS_PATH", TOKEN, CATALOG})

# Guards only the check-and-set at entry and exit, never the caller's reads.
_LOCK = threading.Lock()

# The one active named-device scope, or None.
_ACTIVE = None


@dataclass
class _Scope:
    device: str
    owner: int
    saved: dict = field(repr=False)
    depth: int = 1


def _managed(name):
    # Lowercase "_path" only: MDSplus tree variables are lowercase, and an
    # uppercase match would catch LD_LIBRARY_PATH and the like. FDP_DEV_*
    # names are where the settings come from and must survive every scope.
    if name.startswith(PREFIX):
        return False
    return name.endswith("_path") or name in _ALWAYS_MANAGED


def _restore(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _apply(settings):
    want = {k: v for k, v in settings.values if _managed(k)}
    token = settings.token()
    if token:
        want[TOKEN] = token
    drop = ({k for k in os.environ if _managed(k)} | _ALWAYS_MANAGED) - set(want)
    saved = {k: os.environ.get(k) for k in set(want) | drop}
    try:
        for k in drop:
            os.environ.pop(k, None)
        for k, v in want.items():
            os.environ[k] = v
    except BaseException:
        _restore(saved)
        raise
    return saved


def _enter(settings):
    global _ACTIVE
    me = threading.get_ident()
    with _LOCK:
        if _ACTIVE is None:
            _ACTIVE = _Scope(settings.device, me, _apply(settings))
        elif _ACTIVE.owner != me:
            raise RuntimeError(
                "device scopes are single-threaded: a {!r} scope is active "
                "in another thread".format(_ACTIVE.device))
        elif _ACTIVE.device != settings.device:
            raise RuntimeError(
                "a {!r} read inside a {!r} scope; a pipeline reads one "
                "device".format(settings.device, _ACTIVE.device))
        else:
            _ACTIVE.depth += 1


def _exit():
    global _ACTIVE
    with _LOCK:
        _ACTIVE.depth -= 1
        if _ACTIVE.depth == 0:
            _restore(_ACTIVE.saved)
            _ACTIVE = None


@contextmanager
def native_env(settings):
    """Show the native libraries *settings*' device for the duration.

    For a named device, sets its ``MDS_PATH``, lowercase ``*_path`` tree
    variables, token and ``FDP_STORE_CATALOG``, removes any of those it does
    not supply, and restores them exactly when the outermost scope exits.
    Only lowercase ``*_path`` names are managed (MDSplus tree variables are
    lowercase; uppercase would catch ``LD_LIBRARY_PATH``), never the
    ``FDP_DEV_*`` names the settings come from. The default device changes
    nothing.

    Scopes are single-threaded: one thread at a time may hold one, and may
    nest scopes for the same device. A nested scope for the same device
    keeps the outer scope's settings. Another thread entering, or another
    device in the same thread, raises `RuntimeError`.
    """
    if settings.device is None:
        yield
        return
    _enter(settings)
    try:
        yield
    finally:
        _exit()
