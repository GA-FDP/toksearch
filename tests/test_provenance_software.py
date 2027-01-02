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
import dataclasses
import http.server
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

import MDSplus

from toksearch import MdsSignal, Pipeline, service_versions
from toksearch.backend.serial import SerialRecordSet
from toksearch.device import DeviceSettings
from toksearch.provenance import JsonProvenance
from toksearch.provenance import software
from toksearch.provenance._ask_mdsip import ask
from toksearch.signal.mock_signal import MockSignal

NEW = {"schema": 1, "mdsplus": "stable_release-7-158-2",
       "ptdata": "2.15.2", "image": "1.0.0"}


class _Connection:
    """An mdsip server; `answers` maps an expression to a value or error."""

    def __init__(self, answers):
        self.answers = answers
        self.disconnected = False
        self.asked = []

    def get(self, expression):
        self.asked.append(expression)
        value = self.answers[expression]
        if isinstance(value, Exception):
            raise value
        return mock.Mock(data=lambda: value)

    def disconnect(self):
        self.disconnected = True
        if "disconnect" in self.answers:
            raise self.answers["disconnect"]


class TestTheQuestion(unittest.TestCase):
    """The question itself, as the child process puts it."""

    def _ask(self, answers):
        connection = _Connection(answers)
        with mock.patch.object(MDSplus, "Connection", return_value=connection):
            return ask("fdp://origin/mdsip"), connection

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

    def test_a_function_that_fails_is_not_an_older_server(self):
        error = MDSplus.mdsExceptions.TdiINVCLADSC()
        with self.assertRaises(type(error)):
            self._ask({"FDP_VERSIONS()": error})

    def test_a_failing_disconnect_does_not_replace_the_answer(self):
        result, _ = self._ask({
            "FDP_VERSIONS()": json.dumps(NEW),
            "disconnect": OSError("broken pipe"),
        })
        self.assertEqual(result, NEW)


class TestRealChild(unittest.TestCase):
    """Real child processes."""

    def test_a_server_that_never_answers_is_given_up_on(self):
        server = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(server.close)
        address = "127.0.0.1:%d" % server.getsockname()[1]
        start = time.monotonic()
        with mock.patch.object(software, "TIMEOUT_S", 1):
            result = service_versions(address)
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(
            result, {"error": "TimeoutError: no answer within 1 s"})

    def test_an_unreachable_server_is_an_error_not_an_exception(self):
        result = service_versions("127.0.0.1:1")
        self.assertIn("127.0.0.1:1", result["error"])

    def test_a_local_connection_answers(self):
        result = service_versions("local://x")
        self.assertNotIn("error", result)
        self.assertIsNone(result["ptdata"])
        self.assertTrue(result["mdsplus"])

    def test_the_child_sees_the_environment_it_is_given(self):
        with tempfile.TemporaryDirectory() as directory:
            script = os.path.join(directory, "show.py")
            with open(script, "w") as f:
                f.write("import json, os; print(json.dumps(dict(os.environ)))")
            with mock.patch.object(software, "_ASK_MDSIP", script):
                result = service_versions(
                    "fdp://origin/mdsip", dict(os.environ, ONLY_HERE="1"))
        self.assertEqual(result.get("ONLY_HERE"), "1")
        self.assertNotIn("ONLY_HERE", os.environ)


class TestReadingTheChild(unittest.TestCase):
    def _ask(self, stdout, returncode=0):
        done = subprocess.CompletedProcess([], returncode, stdout=stdout)
        with mock.patch.object(subprocess, "run", return_value=done) as run:
            return service_versions("fdp://origin/mdsip"), run

    def test_the_child_keeps_the_environment_and_not_its_directory(self):
        _, run = self._ask(b"{}\n")
        self.assertIsNone(run.call_args.kwargs.get("env"))
        self.assertEqual(run.call_args.args[0][1], "-P")

    def test_what_the_c_library_prints_is_passed_over(self):
        reply = json.dumps(NEW).encode()
        result, _ = self._ask(b"noise\n" + reply + b"\nmore noise\n")
        self.assertEqual(result, NEW)

    def test_a_child_that_says_nothing_is_named_by_its_exit_status(self):
        result, _ = self._ask(b"", returncode=-11)
        self.assertIn("exit status -11", result["error"])

    def test_a_reply_that_is_not_an_object_is_an_error(self):
        result, _ = self._ask(b"[1, 2]\n")
        self.assertIn("not a JSON object", result["error"])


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
    def _ask(self, token="tok", env=None, **reply):
        handler = type("H", (_Handler,), dict(reply, seen=[]))
        server = http.server.HTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(0.01,),
                         daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/ptdata/versions"
        with mock.patch.dict(os.environ, {"BEARER_TOKEN": token}):
            return service_versions(url, env), handler.seen

    def test_returns_the_reply_and_sends_the_token(self):
        result, seen = self._ask(body=json.dumps(NEW).encode())
        self.assertEqual(result, NEW)
        self.assertEqual(seen, [("/ptdata/versions", "Bearer tok")])

    def test_the_token_comes_from_the_environment_it_is_given(self):
        _, seen = self._ask(env={"BEARER_TOKEN": "other"})
        self.assertEqual(seen[0][1], "Bearer other")
        _, seen = self._ask(env={})
        self.assertIsNone(seen[0][1])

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

    def test_a_reply_that_is_not_an_object_is_an_error(self):
        result, _ = self._ask(body=b'["a"]')
        self.assertIn("not a JSON object", result["error"])

    def test_space_around_the_token_is_dropped(self):
        _, seen = self._ask(token=" tok\n")
        self.assertEqual(seen[0][1], "Bearer tok")

    def test_a_malformed_token_is_not_quoted(self):
        for token in ("dummyA\ndummyB", "dummyA\r\ndummyB",
                      "dummyA\u2019dummyB"):
            with self.subTest(token=token):
                result, seen = self._ask(token=token)
                self.assertIn("BEARER_TOKEN", result["error"])
                self.assertNotIn("dummy", result["error"])
                self.assertEqual(seen, [])

    def test_a_server_that_never_replies_is_given_up_on(self):
        server = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(server.close)
        url = "http://127.0.0.1:%d/versions" % server.getsockname()[1]
        start = time.monotonic()
        with mock.patch.object(software, "TIMEOUT_S", 1):
            result = service_versions(url)
        self.assertLess(time.monotonic() - start, 5)
        self.assertIn("timed out", result["error"])


class TestClientVersions(unittest.TestCase):
    def test_lists_what_is_installed_and_omits_what_is_not(self):
        installed = {"toksearch": "2.0", "toksearch_d3d": "3.0", "other": "1"}

        def version(name):
            if name not in installed:
                raise software.metadata.PackageNotFoundError(name)
            return installed[name]

        with mock.patch.object(software.metadata, "version", version):
            result = software.client_versions()
        self.assertEqual(
            result, {"toksearch": "2.0", "toksearch_d3d": "3.0"})


class TestSignalServices(unittest.TestCase):
    def test_a_signal_has_none_by_default(self):
        self.assertEqual(MockSignal().services(), [])

    def test_a_remote_mds_signal_names_its_server(self):
        sig = MdsSignal(r"\ip", "efit01", location="fdp://origin:8443/mdsip")
        self.assertEqual(sig.services(), ["fdp://origin:8443/mdsip"])
        sig = MdsSignal(r"\ip", "efit01", location="remote://atlas.gat.com")
        self.assertEqual(sig.services(), ["atlas.gat.com"])

    def test_the_environment_names_the_server(self):
        env = {"FDP_MDSIP_URL": "fdp://origin/mdsip"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(MdsSignal(r"\ip", "efit01").services(),
                             ["fdp://origin/mdsip"])

    def test_a_local_mds_signal_has_none(self):
        self.assertEqual(
            MdsSignal(r"\ip", "efit01", location="/trees").services(), [])


class _Remote(MockSignal):
    def services(self):
        return ["fdp://origin/mdsip"]


class _Broken(MockSignal):
    def services(self):
        raise RuntimeError("no settings")


class _Unreadable(_Remote):
    def gather(self, shot):
        raise OSError("no data")


class _Nonsense(MockSignal):
    def services(self):
        return [None, "fdp://origin/mdsip"]


class _Snapshots(JsonProvenance):
    """Keeps what each hook was given, as JSON: the context changes later."""

    def __init__(self, *args):
        super().__init__(*args)
        self.seen = []

    def _keep(self, ctx):
        self.seen.append(json.loads(json.dumps(ctx.to_dict()["software"])))

    def on_compute_start(self, ctx):
        self._keep(ctx)

    def on_compute_end(self, ctx, recordset):
        self._keep(ctx)


class TestRun(unittest.TestCase):
    def _run(self, signal, compute="compute_serial", answers=(NEW, NEW), **kw):
        pipeline = Pipeline([1, 2])
        pipeline.fetch("x", signal)
        run = JsonProvenance("t")
        with mock.patch.object(software, "service_versions",
                               side_effect=list(answers)) as ask:
            getattr(pipeline, compute)(provenance=run, **kw)
        return run._context["software"], ask

    def test_asks_before_and_after(self):
        recorded, _ = self._run(_Remote())
        self.assertEqual(recorded["services"],
                         {"fdp://origin/mdsip": {"start": NEW, "end": NEW}})
        self.assertIn("toksearch", recorded["client"])

    def test_multiprocessing_asks_before_and_after(self):
        recorded, _ = self._run(_Remote(), "compute_multiprocessing",
                                num_workers=2)
        self.assertEqual(recorded["services"],
                         {"fdp://origin/mdsip": {"start": NEW, "end": NEW}})

    def test_an_upgrade_during_the_run_shows(self):
        later = dict(NEW, ptdata="2.16.0")
        recorded, _ = self._run(_Remote(), answers=(NEW, later))
        self.assertEqual(recorded["services"]["fdp://origin/mdsip"],
                         {"start": NEW, "end": later})

    def test_a_lazy_backend_records_only_the_start(self):
        with mock.patch.object(SerialRecordSet, "eager", False):
            recorded, ask = self._run(_Remote())
        self.assertEqual(recorded["services"],
                         {"fdp://origin/mdsip": {"start": NEW}})
        self.assertEqual(ask.call_count, 1)

    def test_a_signal_that_cannot_say_does_not_stop_the_run(self):
        recorded, _ = self._run(_Broken())
        self.assertEqual(recorded["services"], {})

    def test_a_busy_device_scope_does_not_stop_the_run(self):
        with mock.patch.object(software, "native_env",
                               side_effect=RuntimeError("scope busy")):
            recorded, ask = self._run(_Remote())
        self.assertEqual(recorded["error"], {
            "start": "RuntimeError: scope busy",
            "end": "RuntimeError: scope busy"})
        ask.assert_not_called()

    def test_an_error_at_the_end_keeps_the_answers_from_the_start(self):
        addresses = [["fdp://origin/mdsip"], OSError("gone")]
        with mock.patch.object(software, "service_addresses",
                               side_effect=addresses):
            recorded, _ = self._run(_Remote())
        self.assertEqual(recorded["services"],
                         {"fdp://origin/mdsip": {"start": NEW}})
        self.assertEqual(recorded["error"], {"end": "OSError: gone"})

    def test_nothing_is_asked_without_provenance(self):
        pipeline = Pipeline([1])
        pipeline.fetch("x", _Remote())
        with mock.patch.object(software, "service_versions") as ask:
            pipeline.compute_serial()
        ask.assert_not_called()

    def test_software_is_not_part_of_the_input_identity(self):
        pipeline = Pipeline([1])
        pipeline.fetch("x", MockSignal())
        ctx = pipeline._run_context(SerialRecordSet, None)
        other = dataclasses.replace(ctx, software={"client": {"ptdata": "9"}})
        self.assertEqual(ctx.input_identity(), other.input_identity())

    def test_the_backend_has_both_answers_when_told_the_run_ended(self):
        for compute, kw in (("compute_serial", {}),
                            ("compute_multiprocessing", {"num_workers": 2})):
            with self.subTest(compute=compute):
                pipeline = Pipeline([1, 2])
                pipeline.fetch("x", _Unreadable())
                run = _Snapshots("t")
                with mock.patch.object(software, "service_versions",
                                       return_value=NEW):
                    records = getattr(pipeline, compute)(provenance=run, **kw)
                self.assertTrue(all(r.errors for r in records))
                self.assertEqual([s["services"] for s in run.seen], [
                    {"fdp://origin/mdsip": {"start": NEW}},
                    {"fdp://origin/mdsip": {"start": NEW, "end": NEW}},
                ])

    def test_addresses_that_make_no_sense_do_not_stop_the_run(self):
        recorded, ask = self._run(_Nonsense())
        self.assertEqual(recorded["services"], {})
        self.assertEqual(set(recorded["error"]), {"start", "end"})
        self.assertIn("TypeError: ", recorded["error"]["start"])
        ask.assert_not_called()

    def test_the_users_signal_keeps_no_reader(self):
        signal = MdsSignal(r"\ip", "efit01", location="/nonexistent")
        pipeline = Pipeline([1, 2])
        pipeline.fetch("x", signal)
        pipeline.compute_multiprocessing(
            num_workers=2, provenance=JsonProvenance("t"))
        self.assertIsNone(signal._sig)
        signal.set_dims(["times", "rho"])
        self.assertEqual(list(signal.sig.dims), ["times", "rho"])


class TestAskingForADevice(unittest.TestCase):
    """The default device is d3d, so a cmod scope changes the environment."""

    def setUp(self):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("FDP_")}
        env.update(
            FDP_DEFAULT_DEVICE="d3d",
            FDP_MDSIP_URL="fdp://d3d/mdsip",
            FDP_DEV_D3D_FDP_MDSIP_URL="fdp://d3d/mdsip",
            BEARER_TOKEN="d3d-token",
            FDP_DEV_D3D_BEARER_TOKEN="d3d-token",
            FDP_DEV_CMOD_BEARER_TOKEN="cmod-token",
            FDP_DEV_CMOD_FDP_MDSIP_URL="fdp://cmod/mdsip",
        )
        patch = mock.patch.dict(os.environ, env, clear=True)
        patch.start()
        self.addCleanup(patch.stop)

    def _cmod_run(self):
        pipeline = Pipeline([1], device="cmod")
        pipeline.fetch("x", _Remote())
        run = JsonProvenance("t")
        pipeline.compute_serial(provenance=run)
        return run._context["software"]

    def test_the_device_is_in_the_question_and_not_in_the_process(self):
        before = dict(os.environ)
        during = []

        def ask(address, env=None):
            during.append((dict(os.environ), env))
            return NEW

        with mock.patch.object(software, "service_versions", ask):
            self._cmod_run()
        self.assertEqual(len(during), 2)
        for process, env in during:
            # Not assertEqual: its message would show the tokens in there.
            self.assertTrue(process == before)
            self.assertEqual(env["BEARER_TOKEN"], "cmod-token")
            self.assertEqual(env["FDP_MDSIP_URL"], "fdp://cmod/mdsip")

    def test_another_thread_can_read_a_device_during_a_question(self):
        asking, answer = threading.Event(), threading.Event()
        recorded = []

        def ask(address, env=None):
            asking.set()
            answer.wait(30)
            return NEW

        with mock.patch.object(software, "service_versions", ask):
            thread = threading.Thread(
                target=lambda: recorded.append(self._cmod_run()))
            thread.start()
            try:
                self.assertTrue(asking.wait(30))
                for device in ("d3d", "cmod"):
                    with self.subTest(device=device):
                        pipeline = Pipeline([1], device=device)
                        pipeline.fetch("x", MockSignal())
                        self.assertFalse(pipeline.compute_serial()[0].errors)
            finally:
                answer.set()
                thread.join()
        self.assertEqual(recorded[0]["services"],
                         {"fdp://origin/mdsip": {"start": NEW, "end": NEW}})
        self.assertNotIn("error", recorded[0])


class TestServiceAddresses(unittest.TestCase):
    def test_bound_and_unbound_signals_answer_as_they_would_themselves(self):
        settings = DeviceSettings(
            "cmod", (("FDP_MDSIP_URL", "fdp://cmod/mdsip"),))
        env = {"FDP_MDSIP_URL": "fdp://origin/mdsip"}
        with mock.patch.dict(os.environ, env, clear=True):
            unbound = MdsSignal(r"\ip", "efit01")
            for signal, address in (
                    (unbound, "fdp://origin/mdsip"),
                    (unbound.bind(settings), "fdp://cmod/mdsip")):
                with self.subTest(address=address):
                    op = mock.Mock(signal=signal)
                    found = software.service_addresses([op, op, object()])
                    self.assertEqual(found, [address])
                    self.assertIsNone(signal._sig)
                    self.assertEqual(signal.services(), found)


if __name__ == "__main__":
    unittest.main()
