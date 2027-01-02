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
import http.server
import json
import os
import threading
import unittest
from unittest import mock

import MDSplus

from toksearch import service_versions

NEW = {"schema": 1, "mdsplus": "stable_release-7-158-2",
       "ptdata": "2.15.2", "image": "1.0.0"}


class _Connection:
    """An mdsip server; `answers` maps an expression to a value or error."""

    def __init__(self, answers):
        self.answers = answers
        self.disconnected = False
        self.asked = []

    def get(self, expression, timeout=None):
        self.asked.append((expression, timeout))
        value = self.answers[expression]
        if isinstance(value, Exception):
            raise value
        return mock.Mock(data=lambda: value)

    def disconnect(self):
        self.disconnected = True
        if "disconnect" in self.answers:
            raise self.answers["disconnect"]


class TestAskMdsip(unittest.TestCase):
    def _ask(self, answers):
        connection = _Connection(answers)
        with mock.patch.object(MDSplus, "Connection", return_value=connection):
            result = service_versions("fdp://origin/mdsip")
        return result, connection

    def test_returns_what_the_server_reports(self):
        result, connection = self._ask({"FDP_VERSIONS()": json.dumps(NEW)})
        self.assertEqual(result, NEW)
        self.assertTrue(connection.disconnected)

    def test_an_unknown_schema_is_kept_as_it_is(self):
        reply = {"schema": 9, "novel": "x"}
        result, _ = self._ask({"FDP_VERSIONS()": json.dumps(reply)})
        self.assertEqual(result, reply)

    def test_an_older_server_reports_only_its_mdsplus(self):
        result, _ = self._ask({
            "FDP_VERSIONS()": MDSplus.mdsExceptions.TdiUNKNOWN_VAR(),
            "MdsShr->MdsRelease:T()": "stable_release-7-158-2 ",
        })
        self.assertEqual(
            result, {"mdsplus": "stable_release-7-158-2", "ptdata": None})

    def test_both_questions_are_sent_with_a_timeout(self):
        _, connection = self._ask({
            "FDP_VERSIONS()": MDSplus.mdsExceptions.TdiUNKNOWN_VAR(),
            "MdsShr->MdsRelease:T()": "stable_release-7-158-2",
        })
        self.assertEqual(connection.asked, [
            ("FDP_VERSIONS()", 10000),
            ("MdsShr->MdsRelease:T()", 10000),
        ])

    def test_a_failing_disconnect_does_not_replace_the_answer(self):
        result, _ = self._ask({
            "FDP_VERSIONS()": json.dumps(NEW),
            "disconnect": OSError("broken pipe"),
        })
        self.assertEqual(result, NEW)

    def test_an_unreachable_server_is_an_error_not_an_exception(self):
        with mock.patch.object(MDSplus, "Connection",
                               side_effect=OSError("no route")):
            result = service_versions("fdp://origin/mdsip")
        self.assertEqual(result, {"error": "OSError: no route"})


class _Handler(http.server.BaseHTTPRequestHandler):
    status, body, location, seen = 200, b"{}", None, []

    def do_GET(self):
        self.seen.append((self.path, self.headers.get("Authorization")))
        self.send_response(self.status)
        if self.location:
            self.send_header("Location", self.location)
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):
        pass


class TestAskHttp(unittest.TestCase):
    def _ask(self, **reply):
        handler = type("H", (_Handler,), dict(reply, seen=[]))
        server = http.server.HTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/ptdata/versions"
        with mock.patch.dict(os.environ, {"BEARER_TOKEN": "tok"}):
            return service_versions(url), handler.seen

    def test_returns_the_reply_and_sends_the_token(self):
        result, seen = self._ask(body=json.dumps(NEW).encode())
        self.assertEqual(result, NEW)
        self.assertEqual(seen, [("/ptdata/versions", "Bearer tok")])

    def test_an_older_endpoint_reports_nothing(self):
        result, _ = self._ask(status=404)
        self.assertEqual(result, {"ptdata": None})

    def test_a_refusal_is_an_error(self):
        result, _ = self._ask(status=401)
        self.assertIn("401", result["error"])

    def test_a_redirect_is_not_followed(self):
        result, seen = self._ask(status=302, location="/elsewhere")
        self.assertIn("302", result["error"])
        self.assertEqual(len(seen), 1)


if __name__ == "__main__":
    unittest.main()
