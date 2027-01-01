"""Opt-in HTTP scoring for a separately managed model service."""

import json
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def remote_reward(completions, solution, *, url: str, timeout: float = 30):
    """POST one ordered batch. Errors propagate instead of producing false negatives."""
    if urlsplit(url).scheme not in ("http", "https") or not 0 < timeout < float("inf"):
        raise ValueError("external_model requires an HTTP(S) URL and a positive finite timeout")
    payload = json.dumps({"completions": completions, "solutions": solution}).encode()
    request = Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)["scores"]
