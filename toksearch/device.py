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
from dataclasses import dataclass, replace
from typing import Optional, Tuple

from fdp_schema.devenv import (
    DEFAULT_VAR,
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
