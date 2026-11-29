from __future__ import annotations

from pathlib import Path
from typing import Any

import keyring
import pytest
from odsbox.con_i_factory import ConIFactory

from odsblick.connections import Config, ConnectionConfigError, connect, parse_profile_text, portable_file


@pytest.fixture
def factory(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    for mode in ("basic", "m2m", "oidc"):

        def record(_m: str = mode, **kw: Any) -> str:
            calls.append((_m, kw))
            return "con"

        monkeypatch.setattr(ConIFactory, mode, staticmethod(record))
    return calls


@pytest.fixture
def no_keyring(monkeypatch: pytest.MonkeyPatch) -> dict[tuple[str, str], str]:
    stored: dict[tuple[str, str], str] = {}
    monkeypatch.setattr(keyring, "get_password", lambda service, account: stored.get((service, account)))
    return stored


def test_parses_json_and_toml_profiles(tmp_path: Path) -> None:
    toml = tmp_path / "srv.ods-pilot.con.toml"
    toml.write_text(
        'name = "srv"\nurl = "https://h/api"\nauth_type = "m2m"\ntoken_endpoint = "https://id/token"\n'
        'client_id = "cid"\nscope = ["openid"]\n[context_variables]\nLANGUAGE = "en"\n',
        encoding="utf-8",
    )
    config = portable_file(toml)
    assert (config.auth_type, config.client_id, config.scope) == ("m2m", "cid", ["openid"])
    assert config.context_variables == {"LANGUAGE": "en"}
    json_config = parse_profile_text('{"name": "a", "url": "https://h/api", "auth_type": "basic", "username": "u"}')
    assert json_config.account == "https://h/api::u"
    assert "context_variables" not in json_config.portable(include_context_variables=False)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"name": "a", "url": "u", "auth_type": "basic", "username": "u", "password": "hunter2"}', "password"),
        ('{"name": "a", "url": "u", "auth_type": "kerberos"}', "auth_type"),
        ('{"name": "a", "url": "u", "auth_type": "basic", "username": " "}', "username"),
        ('{"name": "a", "url": "u", "auth_type": "basic", "username": "u", "client_id": "c"}', "client_id"),
        ("not = [valid", "neither valid JSON nor TOML"),
    ],
)
def test_rejects_invalid_profiles_without_echoing_values(text: str, message: str) -> None:
    with pytest.raises(ConnectionConfigError, match=message) as info:
        parse_profile_text(text)
    assert "hunter2" not in str(info.value)


def test_connect_dispatches_settings(factory: list[tuple[str, dict[str, Any]]], no_keyring: dict[Any, str]) -> None:
    basic = Config("b", "https://h/api", "basic", username="u", verify_certificate=False, context_variables={"A": "1"})
    connect(basic, "pw", request_timeout=5.0)
    no_keyring[("ods-pilot", "https://h/api::cid")] = "from-keyring"
    connect(Config("m", "https://h/api", "m2m", token_endpoint="https://t", client_id="cid", scope=["s"]))
    connect(Config("o", "https://h/api", "oidc", client_id="cid", webfinger_path_prefix="/ods"))

    (mode_b, kw_b), (mode_m, kw_m), (mode_o, kw_o) = factory
    assert mode_b == "basic" and kw_b["password"] == "pw" and kw_b["verify_certificate"] is False
    assert kw_b["context_variables"] == {"A": "1"} and kw_b["request_timeout"] == 5.0
    assert mode_m == "m2m" and kw_m["client_secret"] == "from-keyring" and kw_m["scope"] == ["s"]
    assert mode_o == "oidc" and kw_o["webfinger_path_prefix"] == "/ods" and "client_secret" not in kw_o


def test_missing_secret_fails_without_prompt(factory: list[Any], no_keyring: dict[Any, str]) -> None:
    with pytest.raises(ConnectionConfigError, match="service 'ods-pilot', account 'https://h/api::u'"):
        connect(Config("b", "https://h/api", "basic", username="u"))
    assert factory == []


def test_atfx_profiles_are_not_opened(factory: list[Any]) -> None:
    with pytest.raises(ConnectionConfigError, match="ATFX"):
        connect(Config("a", "file.atfx", "atfx"))
