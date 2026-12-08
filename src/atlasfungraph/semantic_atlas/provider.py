"""JSON semantic requests with isolated credentials and optional offline replay."""

import base64
import json
import os
import tempfile
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from PIL import Image

from ..config import number, positive_int
from ..credentials import (
    LOOPBACK_HOSTS,
    api_endpoint,
    get_api_key,
    reject_credential_echo,
    validate_key_name,
)
from ..data.frames import fingerprint
from ..relations.remote_prompts import remote_inventory, remote_prompt, remote_proposals
from .atlas import Atlas, parse_remote
from .atlas_prompts import (
    PREVIEW_BATCH_SIZE,
    atlas_delta,
    initial_prompt,
    preview_inventory,
    preview_prompt,
    update_prompt,
)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json_text(value) + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def image_message(rgb):
    image = Image.fromarray(rgb)
    image.thumbnail((768, 768), Image.Resampling.LANCZOS)
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=85)
    encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}


def parse_object(content):
    if not isinstance(content, str):
        raise ValueError("Semantic response has no text content")
    text = content.strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Semantic response must be a JSON object")
    return value


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Chat:
    def __init__(
        self,
        *,
        url,
        model,
        key_env,
        cache_dir=None,
        offline=False,
        timeout=120.0,
        attempts=3,
        max_tokens=6144,
        options=None,
    ):
        endpoint = api_endpoint(url)
        validate_key_name(key_env)
        if not model:
            raise ValueError("Semantic API model must be nonempty")
        local_http = endpoint.scheme == "http" and endpoint.hostname in LOOPBACK_HOSTS
        self.url, self.model, self.key_env = url, model, key_env
        self.cache = Path(cache_dir) if cache_dir else None
        self.offline = offline
        self.timeout = number(timeout, "timeout", minimum=0.1)
        self.attempts = positive_int(attempts, "attempts")
        self.max_tokens = positive_int(max_tokens, "max_tokens")
        self.options = options or {}
        if (
            not isinstance(self.options, dict)
            or {"model", "messages", "max_tokens"} & self.options.keys()
        ):
            raise ValueError("Invalid semantic API options")
        self.allow_credential = endpoint.scheme == "https" or local_http
        handlers = [NoRedirect()]
        if local_http:
            handlers.append(ProxyHandler({}))
        self.opener = build_opener(*handlers)

    def call(self, purpose, prompt, *, validate, images=()):
        content = (
            [{"type": "text", "text": prompt}, *(image_message(rgb) for rgb in images)]
            if images
            else prompt
        )
        payload = {
            **self.options,
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        body = json_text(payload).encode("utf-8")
        digest = sha256(self.url.encode("utf-8") + b"\x00" + body).hexdigest()
        path = self.cache / f"{digest}.json" if self.cache else None
        if path is not None and path.is_file():
            try:
                cached = parse_object(path.read_text(encoding="utf-8"))
                validate(cached)
            except (KeyError, TypeError, ValueError) as exc:
                if self.offline:
                    raise ValueError(
                        f"Invalid saved semantic response for {purpose}: {path}"
                    ) from exc
            else:
                return cached
        if self.offline:
            raise RuntimeError(f"Semantic cache miss for {purpose} ({digest})")
        if not self.allow_credential:
            raise ValueError("Remote semantic API requests must use HTTPS")
        api_key = get_api_key(self.key_env)
        request = Request(
            self.url,
            data=body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        failure = "empty response"
        for attempt in range(self.attempts):
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    completion = json.load(response)
                choice = completion["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise RuntimeError(f"{purpose} response was truncated; increase max_tokens")
                parsed = parse_object(choice["message"]["content"])
                reject_credential_echo(parsed, api_key)
                validate(parsed)
            except HTTPError as exc:
                failure = f"HTTP {exc.code}"
                exc.close()
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    raise RuntimeError(f"{purpose} request failed: {failure}") from None
            except (URLError, TimeoutError, ConnectionError) as exc:
                failure = type(exc).__name__
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                failure = f"invalid JSON completion ({type(exc).__name__})"
            else:
                if path is not None:
                    atomic_json(path, parsed)
                return parsed
            if attempt + 1 < self.attempts:
                sleep(min(8, 2**attempt))
        raise RuntimeError(f"{purpose} request failed after {self.attempts} attempt(s): {failure}")


class Provider:
    def __init__(self, vlm, llm, *, max_remote_templates=24):
        self.vlm, self.llm = vlm, llm
        self.atlas_initial_event = None
        self.atlas_update_response = None
        self.max_remote_templates = positive_int(
            max_remote_templates, "max_remote_templates", minimum=0
        )

    def initialize(self, preview):
        frames, scene_types, descriptions = [], [], []
        for start in range(0, len(preview), PREVIEW_BATCH_SIZE):
            batch = preview[start : start + PREVIEW_BATCH_SIZE]
            keys = [f"preview_{index:04d}" for index in range(start, start + len(batch))]

            def validate(response):
                preview_inventory(response, keys)

            response = self.vlm.call(
                "atlas_preview", preview_prompt(keys), validate=validate, images=batch
            )
            inventory = preview_inventory(response, keys)
            frames.extend(inventory["frames"])
            scene_types.extend(inventory["scene_types"])
            if inventory["scene_description"]:
                descriptions.append(inventory["scene_description"])
        observations = {
            "scene_types": list(dict.fromkeys(scene_types)),
            "scene_description": " ".join(dict.fromkeys(descriptions)),
            "frames": frames,
        }
        prompt, scene = initial_prompt(observations)
        atlas = Atlas.empty()

        def decode(response):
            return atlas_delta(response, atlas, initial_scene=scene)

        response = self.llm.call(
            "atlas_initial",
            prompt,
            validate=lambda value: atlas.merge(decode(value), stage="initial"),
        )
        self.atlas_initial_event = {
            "identity": fingerprint(prompt),
            "prompt_chars": len(prompt),
            "scene_types_observed": observations["scene_types"],
            "scene_description": observations["scene_description"],
            "response": response,
        }
        return decode(response)

    def extend(self, atlas, tags):
        def decode(response):
            return atlas_delta(response, atlas, tags=tags)

        response = self.llm.call(
            "atlas_update",
            update_prompt(atlas, tags),
            validate=lambda value: atlas.merge(decode(value), stage="update"),
        )
        self.atlas_update_response = response
        return decode(response)

    def remote(self, atlas, context):
        inventory, roles = remote_inventory(context)

        def decode(response):
            return remote_proposals(response, atlas, roles)

        response = self.llm.call(
            "remote",
            remote_prompt(inventory, self.max_remote_templates),
            validate=lambda value: parse_remote(decode(value), atlas),
        )
        return decode(response)
