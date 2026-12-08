import json
from io import BytesIO

import pytest

from atlasfungraph.cli import FileSemantics
from atlasfungraph.semantic_atlas.provider import Chat


def test_file_atlas_updates_replay_from_start(tmp_path):
    for name, value in (
        ("atlas", {"objects": []}),
        ("remote", {"remote": []}),
        ("updates", [{"objects": [{"name": "cabinet"}]}]),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    semantics = FileSemantics(
        atlas=tmp_path / "atlas.json",
        remote=tmp_path / "remote.json",
        updates=tmp_path / "updates.json",
    )
    for _ in range(2):
        semantics.initialize([])
        assert semantics.extend(None, ["cabinet"]) == {"objects": [{"name": "cabinet"}]}
        assert semantics.extend(None, ["cabinet"]) == {}


def test_cached_response_validation_recovers_online_and_reports_offline(tmp_path, monkeypatch):
    options = {
        "url": "https://provider.example/v1/chat/completions",
        "model": "fixture",
        "key_env": "ATLASFUNGRAPH_TEST_KEY",
        "cache_dir": tmp_path,
    }
    monkeypatch.setenv(options["key_env"], "fixture-token")
    chat = Chat(**options)
    request_count = 0

    def completion(*args, **kwargs):
        nonlocal request_count
        request_count += 1
        return BytesIO(b'{"choices":[{"message":{"content":"{\\"remote\\":[]}"}}]}')

    def validate(value):
        if value.get("remote") != []:
            raise ValueError("unexpected remote proposals")

    monkeypatch.setattr(chat.opener, "open", completion)
    assert chat.call("test", "return JSON", validate=validate) == {"remote": []}
    (token_file,) = tmp_path.glob("*.json")
    token_file.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid saved semantic response"):
        Chat(**options, offline=True).call("test", "return JSON", validate=validate)
    assert chat.call("test", "return JSON", validate=validate) == {"remote": []}
    monkeypatch.delenv(options["key_env"])
    assert Chat(**options, offline=True).call("test", "return JSON", validate=validate) == {
        "remote": []
    }
    assert request_count == 2


def test_resolves_credentials_from_system_then_environment_then_keyring(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from atlasfungraph.credentials import get_api_key

    name = "ATLASFUNGRAPH_TEST_KEY"
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(tmp_path))
    monkeypatch.setenv(name, "managed-environment-token")
    credential_path = tmp_path / name
    credential_path.write_text("managed-service-token\n", encoding="utf-8")
    calls = []

    def get_password(service, account):
        calls.append((service, account))
        return "managed-keyring-token"

    monkeypatch.setitem(sys.modules, "keyring", SimpleNamespace(get_password=get_password))
    assert get_api_key(name) == "managed-service-token"
    credential_path.unlink()
    assert get_api_key(name) == "managed-environment-token"
    monkeypatch.delenv(name)
    assert get_api_key(name) == "managed-keyring-token"
    assert calls == [("AtlasFunGraph", name)]


def test_provider_uses_system_key_without_saving_it(tmp_path, monkeypatch):
    name = "ATLASFUNGRAPH_TEST_KEY"
    token = "fixture-system-credential"
    credentials = tmp_path / "credentials"
    credentials.mkdir()
    (credentials / name).write_text(token, encoding="utf-8")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(credentials))
    monkeypatch.delenv(name, raising=False)
    cache = tmp_path / "cache"
    chat = Chat(
        url="https://provider.example/v1/chat/completions",
        model="fixture",
        key_env=name,
        cache_dir=cache,
    )
    result = {"remote": []}

    def completion(request, timeout):
        assert request.get_header("Authorization") == f"Bearer {token}"
        assert token.encode() not in request.data
        response = {"choices": [{"message": {"content": json.dumps(result)}}]}
        return BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(chat.opener, "open", completion)
    assert chat.call("test", "return JSON", validate=lambda _: None) == result
    (saved,) = cache.glob("*.json")
    assert token not in saved.read_text(encoding="utf-8")
    result["echo"] = token
    with pytest.raises(RuntimeError, match="response contains the API credential") as failure:
        chat.call("test", "another request", validate=lambda _: None)
    assert token not in str(failure.value)
    assert list(cache.glob("*.json")) == [saved]


def test_remote_http_is_rejected_before_loading_api_key(monkeypatch):
    from atlasfungraph.semantic_atlas import provider

    def forbidden_lookup(name):
        pytest.fail("credentials must only be looked up after checking the endpoint")

    monkeypatch.setattr(provider, "get_api_key", forbidden_lookup)
    chat = Chat(
        url="http://provider.example/v1/chat/completions",
        model="fixture",
        key_env="ATLASFUNGRAPH_TEST_KEY",
    )
    with pytest.raises(ValueError, match="must use HTTPS"):
        chat.call("test", "return JSON", validate=lambda _: None)


def test_provider_does_not_forward_credentials_on_redirect(monkeypatch):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    seen = []

    class Redirect(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.path)
            self.send_response(302)
            self.send_header("Location", "/redirected")
            self.end_headers()

        def do_GET(self):
            seen.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    monkeypatch.setenv("ATLASFUNGRAPH_TEST_KEY", "fixture-token")
    with HTTPServer(("127.0.0.1", 0), Redirect) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            chat = Chat(
                url=f"http://127.0.0.1:{server.server_port}/start",
                model="fixture",
                key_env="ATLASFUNGRAPH_TEST_KEY",
            )
            with pytest.raises(RuntimeError, match="HTTP 302"):
                chat.call("test", "return JSON", validate=lambda _: None)
        finally:
            server.shutdown()
            thread.join()
    assert seen == ["/start"]
