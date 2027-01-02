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

import contextlib
import json
import os
import urllib.error
import urllib.request
from importlib import metadata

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


def client_versions() -> dict:
    """Installed version of each of CLIENT_PACKAGES that is present."""
    found = {}
    for name in CLIENT_PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return found


def service_versions(address: str) -> dict:
    """What the service at *address* says it runs.

    *address* is an mdsip server as ``MDSplus.Connection`` takes it
    (``fdp://host:8443/mdsip``, ``atlas.gat.com``), or the ``http(s)://``
    address of a point endpoint's versions. Returns ``{"error": ...}`` when the
    service cannot be asked, and ``"ptdata": None`` when it does not say.
    """
    try:
        if address.startswith(("http://", "https://")):
            return _ask_http(address)
        return _ask_mdsip(address)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def _ask_mdsip(server):
    # A connection of its own, never the registry's: that one holds the tree
    # state a pipeline's reads rely on.
    import MDSplus

    connection = MDSplus.Connection(server)
    wait_ms = TIMEOUT_S * 1000
    try:
        try:
            reply = connection.get("FDP_VERSIONS()", timeout=wait_ms)
            return json.loads(str(reply.data()))
        except MDSplus.mdsExceptions.TdiException:
            release = connection.get("MdsShr->MdsRelease:T()", timeout=wait_ms)
            return {"mdsplus": str(release.data()).strip(), "ptdata": None}
    finally:
        with contextlib.suppress(Exception):
            connection.disconnect()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # urllib would send the bearer token on to wherever the redirect points.
    def redirect_request(self, *args, **kwargs):
        return None


def _ask_http(url):
    request = urllib.request.Request(url, headers={"User-Agent": "toksearch"})
    token = os.environ.get("BEARER_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=TIMEOUT_S) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"ptdata": None}
        raise
