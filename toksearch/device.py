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
``FDP_DEV_<DEV>_<VAR>`` and gives only the default device the plain names
(``default_tree_path``, ``BEARER_TOKEN``, ...). A read runs as one device:
its ``FDP_DEV_<DEV>_*`` values override the plain names and everything else
passes through. Without ``FDP_DEV_<DEV>_*`` settings, the default device (or
any device when no default is named) reads the plain environment (see
`DeviceSettings.for_device`). A pipeline snapshots its device's settings
once, in the driver, and carries them to its workers pickled with the
pipeline. The token is never in the snapshot: each scope reads it in the
worker, from the environment or from ``~/.fdp``.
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
                "this running under `fdp run`? or, outside `fdp run` with your own "
                "exports, set FDP_DEFAULT_DEVICE={} to read the plain environment".format(env_prefix(device), device, device))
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


# Guards only the check-and-set at entry and exit, never the caller's reads.
_LOCK = threading.Lock()

# The one active scope that changed the environment, or None.
_ACTIVE = None


@dataclass
class _Scope:
    device: str
    owner: int
    saved: dict = field(repr=False)
    depth: int = 1


def _wanted(settings):
    """What a read of *settings*' device needs: name -> value, None = unset.

    Every ``FDP_DEV_<DEV>_X`` in the snapshot overrides plain ``X``; any
    other name is left as it is. The token and the catalog pin are resolved
    for the device. The plain ones belong to the default device, so another
    device without its own gets none: one device's token never reaches
    another device's origin.
    """
    want = dict(settings.values)
    want[TOKEN] = settings.token()
    if CATALOG not in want and not settings.is_default():
        want[CATALOG] = None
    return want


def _changes(want):
    return {k: v for k, v in want.items() if os.environ.get(k) != v}


def _restore(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _apply(changes):
    saved = {k: os.environ.get(k) for k in changes}
    try:
        for k, v in changes.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    except BaseException:
        _restore(saved)
        raise
    return saved


def _enter(settings, changes):
    global _ACTIVE
    me = threading.get_ident()
    with _LOCK:
        if _ACTIVE is None:
            _ACTIVE = _Scope(settings.device, me, _apply(changes))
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

    For a named device, every ``FDP_DEV_<DEV>_X`` it has overrides plain
    ``X``; every other name passes through untouched. ``BEARER_TOKEN`` is the
    device's token (unset if it has none) and ``FDP_STORE_CATALOG`` the pin
    the settings carry; without one, the default device keeps the plain pin
    and another device gets none. Everything is restored exactly when the
    outermost scope exits. `DEFAULT` changes nothing. An expired plain token
    is replaced by the stored one, which makes a default-device scope a
    changing one (it then takes the single-thread slot).

    A scope that would change nothing touches nothing and takes no lock: a
    pipeline reading the default device under `fdp run` is that case.
    Otherwise scopes are single-threaded: one thread at a time may hold one,
    and may nest scopes for the same device (the outer scope's settings
    stay). Another thread entering, or another device in the same thread,
    raises `RuntimeError`.
    """
    if settings.device is None:
        yield
        return
    changes = _changes(_wanted(settings))
    # Inside an active scope the environment already looks changed-to, so
    # "no change" there still has to pass the owner and device checks.
    if not changes and _ACTIVE is None:
        yield
        return
    _enter(settings, changes)
    try:
        yield
    finally:
        _exit()
