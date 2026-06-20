# Experimental: the Antigravity backend

This folder holds a fun-but-non-portable backend that gets **free Gemini calls by
driving the [Antigravity](https://antigravity.google) desktop app via UI automation** —
screen capture, on-device OCR, and simulated keystrokes. There is no API and no key;
Helm literally types into the app's chat box and reads the answer back off the screen.

It is isolated here because it only works in a very specific local setup. The core
router (`helm/`) treats it as an optional backend: if it cannot be imported or the app
is not running, every Antigravity call returns a clean `{"error": ...}` instead of
crashing. **Helm is fully usable without anything in this folder.**

## Requirements

- macOS (uses Apple Quartz for window/mouse control and Apple Vision for OCR)
- The Antigravity desktop app installed and running (`BUNDLE_ID = com.google.antigravity`)
- `pip install pyobjc-framework-Quartz pyobjc-framework-Vision`
- Screen Recording + Accessibility permissions granted to your terminal/Python

`bridge_client.py` is an alternative path that talks to a small HTTP server exposed by a
companion VS Code extension running inside Antigravity (port 7891), avoiding screen
scraping. The extension itself is not included.

`delegate.py` shells out to an `antigravity` CLI (`ANTIGRAVITY_CLI`, default
`~/.local/bin/antigravity`) to dispatch agent-mode tasks.

## Enabling it

The adapter in `helm/antigravity_backend.py` automatically adds this folder to
`sys.path` and imports `antigravity`. To use it, just install the dependencies above
and have the app running. To hard-disable it, set `HELM_DISABLE_ANTIGRAVITY=1`.

## Status

Experimental and brittle by nature (UI automation breaks when the app's layout
changes). Treat it as a reference for the "free local frontier-model" idea, not as
production infrastructure.
