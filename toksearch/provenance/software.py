# Copyright 2026 General Atomics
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
"""The software behind a run: local packages, and the services it read from.

Asking never raises. A service that cannot answer is recorded as such, because
a missing version must not cost the user a completed run.
"""

import copy
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from importlib import metadata

from ..device import native_env

#: Packages that turn stored bytes into the values a run returns.
CLIENT_PACKAGES = (
    "toksearch",
    "toksearch_d3d",
    "toksearch_mast",
    "toksearch_cmod",
    "toksearch_imas",
    "imas_composer",
    "ptdata",
    "MDSplus",
)

TIMEOUT_S = 10

_ASK_MDSIP = os.path.join(os.path.dirname(__file__), "_ask_mdsip.py")


def client_versions() -> dict:
    """Installed version of each of CLIENT_PACKAGES that is present."""
    found = {}
    for name in CLIENT_PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return found


def service_versions(address: str, env=None) -> dict:
    """What the service at *address* says it runs.

    *address* is an mdsip server as ``MDSplus.Connection`` takes it
    (``fdp://host:8443/mdsip``, ``atlas.gat.com``), or the ``http(s)://``
    address of a point endpoint's versions. Returns ``{"error": ...}`` when the
    service cannot be asked, and ``"ptdata": None`` when it does not say.
    An http(s) address is sent BEARER_TOKEN, so call this under ``fdp run``.
    *env* is the environment to ask with, by default this process's own.
    """
    try:
        if address.startswith(("http://", "https://")):
            answer = _ask_http(address, env)
        else:
            answer = _ask_mdsip(address, env)
        if not isinstance(answer, dict):
            raise ValueError("the reply is not a JSON object")
        return answer
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def _ask_mdsip(server, env):
    # A process of its own: it can be killed, and it leaves alone the
    # connections whose tree state a pipeline's reads rely on.
    try:
        # -P: this directory has a code.py, which would shadow the library's.
        child = subprocess.run(
            [sys.executable, "-P", _ASK_MDSIP, server],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=TIMEOUT_S,
            env=env,
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"no answer within {TIMEOUT_S} s") from None
    # The C library may print to stdout too.
    for line in reversed(child.stdout.splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            pass
    raise RuntimeError(f"no answer (exit status {child.returncode})")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # urllib would send the bearer token on to wherever the redirect points.
    def redirect_request(self, *args, **kwargs):
        return None


def _ask_http(url, env):
    request = urllib.request.Request(url, headers={"User-Agent": "toksearch"})
    token = (os.environ if env is None else env).get("BEARER_TOKEN", "").strip()
    if token:
        # http.client quotes a header it rejects, and the error is recorded.
        if not (token.isascii() and token.isprintable()):
            raise ValueError(
                "BEARER_TOKEN has a character that is not printable ASCII"
            )
        request.add_header("Authorization", f"Bearer {token}")
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=TIMEOUT_S) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"ptdata": None}
        raise


def service_addresses(operations) -> list:
    """The services *operations* fetch from, sorted, without repeats."""
    found = set()
    for op in operations:
        signal = getattr(op, "signal", None)
        if signal is None:
            continue
        try:
            # A copy: services() caches the reader, and a later set_dims() on
            # the user's signal would not reach it.
            found.update(copy.copy(signal).services())
        except Exception:
            # A signal that cannot say where it reads says why when it is
            # fetched; that error belongs to the record, not here.
            continue
    return sorted(found)


def ask_services(software, operations, settings, when):
    """Add each service's answer to *software*, in place, under *when*."""
    try:
        # Not held while asking: it would stop other threads' reads for as
        # long as a service takes to answer.
        with native_env(settings):
            addresses = service_addresses(operations)
            env = dict(os.environ)
        for address in addresses:
            answers = software["services"].setdefault(address, {})
            answers[when] = service_versions(address, env)
    except Exception as e:
        # Such as native_env, when another thread holds a device scope.
        errors = software.setdefault("error", {})
        errors[when] = f"{type(e).__name__}: {e}"
