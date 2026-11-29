# Portions of this file are adapted from odsbox-cli (src/odsbox_cli/connections.py,
# commit 206a444b677a2e73b7893a9efb498685fa717b1b),
# Copyright 2026 odsbox-cli contributors, licensed under the Apache License, Version 2.0.
# See licenses/odsbox-cli-LICENSE.
#
# Modifications for odsblick: registry, template and CLI handling removed; terminal prompting
# is opt-in for non-interactive Panel/Jupyter use; connection/request timeouts and parsing
# from text added; profile identity helpers added.
"""Portable, secret-free ODS connection profiles and ConI creation."""

from __future__ import annotations

import getpass
import json
import sys
import tomllib
import uuid
import warnings
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import keyring
import keyring.errors
from jsonschema import Draft202012Validator
from odsbox import ConI
from odsbox.con_i_factory import ConIFactory

KEYRING_SERVICE = "ods-pilot"

COMMON = {"name", "url", "auth_type", "verify_certificate", "context_variables"}
MODES = {
    "basic": {"username"},
    "m2m": {"token_endpoint", "client_id", "scope"},
    "oidc": {"client_id", "redirect_uri", "webfinger_path_prefix", "redirect_url_allow_insecure"},
    "atfx": set(),
}
REQUIRED = {
    "basic": {"username"},
    "m2m": {"token_endpoint", "client_id"},
    "oidc": {"client_id", "redirect_uri"},
    "atfx": set(),
}
STRING_FIELDS = {
    "name",
    "url",
    "username",
    "token_endpoint",
    "client_id",
    "redirect_uri",
    "webfinger_path_prefix",
    "id",
}
SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["name", "url", "auth_type"],
    "additionalProperties": False,
    "properties": {
        **{name: {"type": "string"} for name in STRING_FIELDS},
        "auth_type": {"enum": list(MODES)},
        "verify_certificate": {"type": "boolean"},
        "redirect_url_allow_insecure": {"type": "boolean"},
        "scope": {"type": "array", "items": {"type": "string", "minLength": 1}},
        "context_variables": {"type": "object", "additionalProperties": {"type": "string"}},
    },
}


class ConnectionConfigError(ValueError):
    """Raised for invalid connection profiles or unavailable credentials."""


@dataclass(frozen=True)
class Config:
    name: str
    url: str
    auth_type: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    username: str = ""
    token_endpoint: str = ""
    client_id: str = ""
    scope: list[str] = field(default_factory=list)
    redirect_uri: str = "http://127.0.0.1:12345"
    webfinger_path_prefix: str = ""
    redirect_url_allow_insecure: bool = False
    verify_certificate: bool = True
    context_variables: dict[str, str] = field(default_factory=dict)

    @property
    def account(self) -> str:
        """Keyring account used for the secret of this profile."""
        return f"{self.url}::{self.username or self.client_id}"

    @property
    def context_key(self) -> str:
        """Identity of server, authentication mode and principal; scopes cached IDs and saved state."""
        return f"{self.auth_type}::{self.account}"

    @property
    def needs_secret(self) -> bool:
        return self.auth_type in {"basic", "m2m"}

    def portable(self, *, include_context_variables: bool = True) -> dict[str, Any]:
        """Return the secret-free portable representation of this profile."""
        data = asdict(self)
        keep = COMMON | MODES[self.auth_type]
        if not include_context_variables:
            keep = keep - {"context_variables"}
        return {key: value for key, value in data.items() if key in keep}

    @classmethod
    def parse(cls, data: object, *, portable: bool = False) -> Config:
        errors = sorted(Draft202012Validator(SCHEMA).iter_errors(data), key=lambda e: str(e.path))
        if errors:
            error = errors[0]
            location = "/".join(str(part) for part in error.absolute_path) or "profile"
            if error.validator == "additionalProperties" and isinstance(error.instance, dict):
                unknown = sorted(set(error.instance) - set(SCHEMA["properties"]))
                raise ConnectionConfigError(f"Unsupported connection fields: {', '.join(unknown)}")
            raise ConnectionConfigError(f"Invalid connection field '{location}': {error.validator} constraint violated")
        if not isinstance(data, dict):
            raise ConnectionConfigError("Connection must be an object")
        mode = data["auth_type"]
        required = {"name", "url"} | REQUIRED[mode]
        if portable:
            unexpected = set(data) - COMMON - MODES[mode]
            if unexpected:
                raise ConnectionConfigError(f"Unexpected portable fields: {', '.join(sorted(unexpected))}")
        for key in sorted(required):
            if not isinstance(data.get(key), str) or not data[key].strip():
                raise ConnectionConfigError(f"Connection requires a non-empty {key}")
        if "id" in data and not data["id"].strip():
            raise ConnectionConfigError("Connection id must not be empty")
        return cls(**data)


def parse_profile_text(text: str, *, suffix: str = "") -> Config:
    """Parse a portable JSON or TOML profile. ``suffix`` (e.g. ``.toml``) selects the format if known."""
    text = text.removeprefix("\ufeff")
    try:
        if suffix.lower() == ".toml":
            data: object = tomllib.loads(text)
        else:
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConnectionConfigError(f"Profile is neither valid JSON nor TOML: {exc}") from None
    return Config.parse(data, portable=True)


def portable_file(path: Path) -> Config:
    """Read a portable JSON/TOML connection profile from ``path``."""
    return parse_profile_text(path.read_text(encoding="utf-8-sig"), suffix=path.suffix)


def secret_for(
    config: Config,
    *,
    allow_prompt: bool = False,
    prompt: Callable[[str], str] | None = None,
) -> str:
    """Resolve the Basic/M2M secret from the OS keyring, optionally prompting securely on a terminal."""
    try:
        secret = keyring.get_password(KEYRING_SERVICE, config.account)
    except keyring.errors.KeyringError as exc:
        warnings.warn(f"Keyring unavailable ({type(exc).__name__})", stacklevel=2)
        secret = None
    if secret is not None:
        return secret
    kind = "password" if config.auth_type == "basic" else "client secret"
    if not allow_prompt or not sys.stdin.isatty():
        raise ConnectionConfigError(
            f"No {kind} provided and none stored in the OS keyring "
            f"(service '{KEYRING_SERVICE}', account '{config.account}')."
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        return (prompt or getpass.getpass)(f"{config.name} {kind}: ")


def connect(
    config: Config,
    secret: str | None = None,
    *,
    allow_prompt: bool = False,
    connection_timeout: float = 60.0,
    request_timeout: float = 600.0,
) -> ConI:
    """Open a caller-owned ConI for ``config``. Empty secrets fall back to the keyring."""
    common: dict[str, Any] = {
        "url": config.url,
        "verify_certificate": config.verify_certificate,
        "context_variables": config.context_variables or None,
        "connection_timeout": connection_timeout,
        "request_timeout": request_timeout,
    }
    if config.auth_type == "atfx":
        raise ConnectionConfigError("ATFX profiles are recognized, but opening local ATFX files is not supported")
    if config.needs_secret and not secret:
        secret = secret_for(config, allow_prompt=allow_prompt)
    if config.auth_type == "basic":
        assert secret is not None
        return ConIFactory.basic(username=config.username, password=secret, **common)
    if config.auth_type == "m2m":
        assert secret is not None
        return ConIFactory.m2m(
            token_endpoint=config.token_endpoint,
            client_id=config.client_id,
            client_secret=secret,
            scope=config.scope or None,
            **common,
        )
    if config.auth_type == "oidc":
        return ConIFactory.oidc(
            client_id=config.client_id,
            redirect_uri=config.redirect_uri,
            redirect_url_allow_insecure=config.redirect_url_allow_insecure,
            webfinger_path_prefix=config.webfinger_path_prefix,
            **common,
        )
    raise ConnectionConfigError(f"Unsupported authentication type {config.auth_type!r}")


def profile_from_mapping(data: Mapping[str, Any]) -> Config:
    """Validate a portable profile mapping (e.g. built from UI fields)."""
    return Config.parse(dict(data), portable=True)
