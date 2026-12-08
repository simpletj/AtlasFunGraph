"""Read API credentials provisioned outside the project."""

import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

KEYRING_SERVICE = "AtlasFunGraph"
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def validate_key_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("key_env must be a credential name such as ATLASFUNGRAPH_LLM_KEY")


def get_api_key(name):
    """Read a systemd credential, a managed environment variable, or the OS keyring."""
    validate_key_name(name)
    directory = os.environ.get("CREDENTIALS_DIRECTORY")
    value = None
    if directory:
        try:
            value = (Path(directory) / name).read_text(encoding="utf-8")
        except FileNotFoundError:
            pass
        except UnicodeError:
            raise ValueError(f"System credential {name} must contain a single API token") from None
    if not value:
        value = os.environ.get(name)
    if not value:
        try:
            import keyring
        except ImportError:
            raise ValueError(
                f"Credential {name} is unavailable. Provision it through the system or install AtlasFunGraph with the credentials extra for OS keyring access."
            ) from None
        try:
            value = keyring.get_password(KEYRING_SERVICE, name)
        except keyring.errors.KeyringError:
            raise ValueError(f"Could not read credential {name} from the OS keyring") from None
    if not value:
        raise ValueError(f"Credential {name} is missing from the AtlasFunGraph system keyring")
    key = value.strip()
    if not re.fullmatch(r"[!-~]+", key):
        raise ValueError(f"Credential {name} must contain a single ASCII API token")
    return key


def api_endpoint(url):
    try:
        endpoint = urlsplit(url)
        if (
            endpoint.scheme in {"http", "https"}
            and endpoint.hostname
            and endpoint.username is None
            and endpoint.password is None
            and not endpoint.query
            and not endpoint.fragment
        ):
            # Accessing port checks that a supplied value is numeric and in range.
            _ = endpoint.port
            return endpoint
    except (TypeError, ValueError):
        pass
    raise ValueError("Use a complete API endpoint URL without credentials, query, or fragment")


def reject_credential_echo(response, key):
    escaped_key = json.dumps(key)[1:-1]
    if escaped_key in json.dumps(response, ensure_ascii=False):
        raise RuntimeError("Provider response contains the API credential and was discarded")
