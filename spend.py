"""Read the OpenRouter key's spend, and stop a stage before it passes its share of the cap."""

from __future__ import annotations

import json
import urllib.request

from program import KEY_FILE

CAP_USD = 50.0


def used() -> float:
    key = KEY_FILE.read_text(encoding="utf-8").strip()
    req = urllib.request.Request("https://openrouter.ai/api/v1/key",
                                 headers={"Authorization": f"Bearer {key}"})
    return float(json.load(urllib.request.urlopen(req))["data"]["usage"])


def guard(stage: str, stage_cap: float, start: float) -> None:
    now = used()
    if now - start > stage_cap or now > CAP_USD - 0.5:
        raise SystemExit(f"{stage}: spend ${now - start:.2f} reached its cap "
                         f"(${stage_cap:.2f}); total ${now:.2f} of ${CAP_USD:.2f}")
