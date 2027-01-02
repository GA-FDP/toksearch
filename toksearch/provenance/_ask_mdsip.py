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
"""Ask an mdsip server what it runs, in a process that can be killed.

Over ``fdp://`` a stalled server blocks inside C and ignores the client's
timeout. Run with the server as the only argument; prints one line of JSON.
Importing toksearch here would slow every question.
"""

import json
import sys

import MDSplus


def ask(server):
    connection = MDSplus.Connection(server)
    try:
        try:
            return json.loads(str(connection.get("FDP_VERSIONS()").data()))
        except MDSplus.mdsExceptions.TdiUNKNOWN_VAR:
            release = connection.get("MdsShr->MdsRelease:T()")
            return {"mdsplus": str(release.data()).strip(), "ptdata": None}
    finally:
        try:
            connection.disconnect()
        except Exception:
            pass  # the answer is already in hand


if __name__ == "__main__":
    try:
        answer = ask(sys.argv[1])
    except Exception as e:
        answer = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(answer), flush=True)
