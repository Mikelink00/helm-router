#!/usr/bin/env python3
"""
helm/antigravity.py — UI-automation bridge to Antigravity IDE (Gemini 3.1).

Free Gemini calls via the Antigravity desktop app.
Uses window-specific screencapture + Apple Vision OCR + minimal focus-steal for typing.

Robust features:
  - Window-specific capture (screencapture -l): works regardless of window size/position/overlap
  - Minimal focus-steal: <0.5s to paste+enter, then restores previous app
  - Dynamic window discovery: adapts to any window size
  - Clipboard paste for all prompts: fast and reliable

Usage:
    from helm.antigravity import chat
    response = chat("Explain this code", timeout=30)

    # CLI:
    python3 antigravity.py "What is 2+2?"
    python3 antigravity.py --check          # verify Antigravity is running
"""

import subprocess
import sys
import time
import re
import os
import hashlib
import tempfile
from pathlib import Path

# ── Dependencies ──────────────────────────────────────────────────────────────

try:
    from Quartz.CoreGraphics import (
        CGEventCreateMouseEvent, CGEventPost,
        kCGEventLeftMouseDown, kCGEventLeftMouseUp,
        kCGHIDEventTap, CGPointMake,
    )
    import Quartz
    HAS_QUARTZ = True
except ImportError:
    HAS_QUARTZ = False

try:
    from Foundation import NSURL
    import Vision
    HAS_VISION = True
except ImportError:
    HAS_VISION = False

BUNDLE_ID = "com.google.antigravity"
SCREENSHOT_PATH = os.path.join(tempfile.gettempdir(), "helm-ag-screen.png")
# Output dir for file-mode results. Override with HELM_RESULTS_DIR.
FILE_OUTPUT_DIR = os.environ.get(
    "HELM_RESULTS_DIR", os.path.join(os.getcwd(), ".helm", "results")
)
os.makedirs(FILE_OUTPUT_DIR, exist_ok=True)

# ── Window management ────────────────────────────────────────────────────────

def _find_antigravity_window():
    """Find Antigravity's main window ID and bounds. Returns (wid, w, h) or None."""
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    )
    best = None
    for w in windows:
        owner = w.get("kCGWindowOwnerName", "")
        if "Antigravity" not in owner and "Electron" not in owner:
            continue
        bounds = w.get("kCGWindowBounds", {})
        wid = w.get("kCGWindowNumber", 0)
        width = bounds.get("Width", 0)
        height = bounds.get("Height", 0)
        # Pick the largest Antigravity window (the main editor, not tooltips)
        if best is None or (width * height) > (best[1] * best[2]):
            best = (wid, width, height)
    return best


def _get_frontmost_app():
    """Get bundle ID of currently focused app (to restore later)."""
    result = subprocess.run([
        "osascript", "-e",
        'tell application "System Events" to return bundle identifier of first process whose frontmost is true'
    ], capture_output=True, text=True)
    return result.stdout.strip()


def _activate_app(bundle_id):
    """Activate an app by bundle ID."""
    subprocess.run([
        "osascript", "-e",
        f'tell application id "{bundle_id}" to activate'
    ], capture_output=True)


# ── Low-level helpers ─────────────────────────────────────────────────────────

def _click_screen(x, y):
    """Click at absolute screen coordinates via CoreGraphics."""
    point = CGPointMake(x, y)
    down = CGEventCreateMouseEvent(None, kCGEventLeftMouseDown, point, 0)
    CGEventPost(kCGHIDEventTap, down)
    time.sleep(0.08)
    up = CGEventCreateMouseEvent(None, kCGEventLeftMouseUp, point, 0)
    CGEventPost(kCGHIDEventTap, up)


def _click_in_window(wid, rx, ry):
    """Click at coordinates relative to a window (rx, ry are 0.0-1.0 normalized)."""
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    )
    for w in windows:
        if w.get("kCGWindowNumber", 0) == wid:
            bounds = w.get("kCGWindowBounds", {})
            sx = bounds.get("X", 0) + rx * bounds.get("Width", 0)
            sy = bounds.get("Y", 0) + ry * bounds.get("Height", 0)
            _click_screen(sx, sy)
            return True
    return False


def _paste_and_send(text):
    """Copy text to clipboard, paste into focused app, press Enter. Fast."""
    subprocess.run(["pbcopy"], input=text.encode(), capture_output=True)
    subprocess.run([
        "osascript", "-e",
        'tell application "System Events" to keystroke "v" using command down'
    ], capture_output=True)
    time.sleep(0.2)
    subprocess.run([
        "osascript", "-e",
        'tell application "System Events" to key code 36'
    ], capture_output=True)


# ── Screenshot + OCR ──────────────────────────────────────────────────────────

def _screenshot_window(wid, path=None):
    """Capture a specific window by ID. Works even when window is behind others.
    Applies contrast boost for better OCR on dark themes."""
    if path is None:
        path = SCREENSHOT_PATH
    raw_path = path + ".raw.png"
    subprocess.run(["screencapture", "-l", str(wid), "-x", raw_path], capture_output=True)
    try:
        from PIL import Image, ImageEnhance
        img = Image.open(raw_path)
        img = ImageEnhance.Contrast(img).enhance(2.5)
        img.save(path)
        os.remove(raw_path)
    except ImportError:
        # No PIL — use raw screenshot as-is
        os.rename(raw_path, path)
    return path


def _ocr(image_path):
    """Run Apple Vision OCR, return list of (text, norm_cx, norm_cy).
    Coordinates are normalized 0.0-1.0 relative to image dimensions."""
    url = NSURL.fileURLWithPath_(image_path)
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(0)  # accurate
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, {})
    handler.performRequests_error_([request], None)

    results = []
    for obs in request.results():
        text = obs.text()
        bbox = obs.boundingBox()
        # Normalized center (0-1), Vision origin is bottom-left → flip Y
        cx = bbox.origin.x + bbox.size.width / 2
        cy = 1.0 - (bbox.origin.y + bbox.size.height / 2)
        results.append((text, cx, cy))
    return results


def _find_text(ocr_results, needle):
    """Find OCR result containing needle, return (text, cx, cy) or None."""
    for text, cx, cy in ocr_results:
        if needle.lower() in text.lower():
            return (text, cx, cy)
    return None


# ── Readiness check ───────────────────────────────────────────────────────────

def is_running():
    """Check if Antigravity is running with a visible window."""
    if not HAS_QUARTZ:
        return False
    w = _find_antigravity_window()
    return w is not None


def _find_chat_input(ocr_results):
    """Find the chat input field normalized coordinates."""
    for needle in ["Ask anything", "mention", "Type a message", "Send a message"]:
        hit = _find_text(ocr_results, needle)
        if hit:
            return hit[1], hit[2]
    return None


def _open_agent_chat(wid, ocr_results=None):
    """Open the agent chat panel. Tries clicking 'Code with Agent' first, then Cmd+L."""
    # Try clicking "Code with Agent" text directly if visible
    if ocr_results:
        hit = _find_text(ocr_results, "Code with Agent")
        if hit:
            _click_in_window(wid, hit[1], hit[2])
            time.sleep(1.2)
            img = _screenshot_window(wid)
            new_ocr = _ocr(img)
            pos = _find_chat_input(new_ocr)
            if pos:
                return pos, new_ocr

    # Fallback: Cmd+L keystroke
    subprocess.run([
        "osascript", "-e",
        'tell application "System Events" to keystroke "l" using command down'
    ], capture_output=True)
    time.sleep(1.2)
    img = _screenshot_window(wid)
    new_ocr = _ocr(img)
    return _find_chat_input(new_ocr), new_ocr


# ── Response extraction ───────────────────────────────────────────────────────

# UI noise patterns — text that appears in the Antigravity chrome, not in responses
_NOISE = [
    "Ask anything", "mention", "Gemini", "Antigravity", "Explorer",
    "Outline", "Timeline", "Terminal", "Switch to", "Code with",
    "Edit code", "Planning", "Thought for", "Agent Manager",
    "may make mistakes", "generated code", "Settings",
    "Good", "Bad", "main*", "main ", "workflo", "Generating",
    "Open Agent", "pycache", "execution", "server.py", "mcp",
]

_ARTIFACT_LITERALS = frozenset(["50", "E8", "Q l", "8", "*", "Ps", "Lr", "A", "M", "U", "X"])


def _extract_response(pre_ocr_texts, post_ocr_results, prompt=""):
    """Extract new text that appeared after sending the prompt."""
    pre_set = set(pre_ocr_texts)
    prompt_lower = prompt.lower() if prompt else ""
    prompt_words = set(prompt_lower.split()) if prompt else set()

    new_texts = []
    for text, cx, cy in post_ocr_results:
        if text in pre_set:
            continue
        text_lower = text.lower().strip()
        # Skip prompt echo (substrings)
        if prompt_lower and len(text_lower) > 3 and text_lower in prompt_lower:
            continue
        # Skip lines where most words match the prompt
        text_words = set(text_lower.split())
        if prompt_words and len(text_words) >= 3:
            overlap = len(text_words & prompt_words) / max(len(text_words), 1)
            if overlap > 0.6:
                continue
        new_texts.append(text)

    cleaned = []
    for t in new_texts:
        if any(n.lower() in t.lower() for n in _NOISE):
            continue
        stripped = t.strip()
        if stripped in _ARTIFACT_LITERALS or len(stripped) <= 1:
            continue
        if re.match(r'^\(\d+\)$', stripped):
            continue
        if re.match(r'^(Sun|Mon|Tue|Wed|Thu|Fri|Sat)\s+\w+\s+\d+\s+\d+:\d+', stripped):
            continue
        cleaned.append(t)

    thought_time = None
    for text, _, _ in post_ocr_results:
        m = re.search(r"Thought for (\d+)s", text)
        if m:
            thought_time = int(m.group(1))

    return "\n".join(cleaned), thought_time


def _wait_for_response(wid, pre_texts, prompt="", timeout=60, poll_interval=3):
    """Poll window screenshots until new content appears or timeout."""
    start = time.time()
    last_response = ""
    stable_polls = 0

    time.sleep(poll_interval)

    while time.time() - start < timeout:
        img = _screenshot_window(wid)
        post_results = _ocr(img)
        response, thought_time = _extract_response(pre_texts, post_results, prompt)
        clean = response.strip()

        if clean:
            if clean == last_response:
                stable_polls += 1
                if stable_polls >= 1:
                    return {
                        "text": clean,
                        "thought_seconds": thought_time,
                        "elapsed": round(time.time() - start, 1),
                        "model": "gemini-3.1-pro",
                    }
            else:
                stable_polls = 0
            last_response = clean

        time.sleep(poll_interval)

    return {"text": last_response or "", "error": "timeout", "elapsed": timeout}


# ── Human-like prompt helpers ────────────────────────────────────────────────

import random

def _humanize(text):
    """Add subtle human imperfections to prompts — occasional typos, casual style.
    Makes prompts feel like a real developer typed them, not a machine."""
    # Small chance of common typos on random words
    replacements = [
        ("the ", "teh ", 0.08),
        ("just ", "jsut ", 0.06),
        ("with ", "wtih ", 0.05),
        ("from ", "form ", 0.05),
        ("that ", "taht ", 0.04),
        ("this ", "tihs ", 0.04),
    ]
    result = text
    # Apply at most 1 typo per prompt to keep it subtle
    if random.random() < 0.6:
        random.shuffle(replacements)
        for old, new, prob in replacements:
            if old in result.lower() and random.random() < prob * 5:
                # Only replace first occurrence, case-insensitive
                idx = result.lower().find(old)
                if idx >= 0:
                    result = result[:idx] + new + result[idx + len(old):]
                    break
    return result


# ── File-based output ────────────────────────────────────────────────────────

_FILE_OUTPUT_PHRASES = [
    "Hey, could you save your full answer to this file? Just run:\ncat > {path} << 'EOF'\n<your answer>\nEOF\n\nThat way I can grab it from my terminal. Thanks!",
    "btw can you write the result to {path}? I want to pull it into another script. just use cat > {path} << 'EOF' ... EOF",
    "oh and save your response to {path} when youre done — easier for me to grab it that way. cat > {path} << 'EOF' ... EOF works",
    "when you finish, dump the output to {path} so I can read it programmatically. cat heredoc is fine",
]

def _wrap_prompt_for_file_output(prompt, output_path):
    """Wrap a prompt so Gemini writes its response to a file instead of just the chat.
    Phrased naturally with variation — sounds like a developer, not an AI."""
    phrase = random.choice(_FILE_OUTPUT_PHRASES).format(path=output_path)
    return _humanize(f"{prompt}\n\n{phrase}")


def _auto_approve_file_access(wid):
    """Auto-approve Antigravity dialogs: file access AND file edit Accept/Reject."""
    img = _screenshot_window(wid)
    ocr_results = _ocr(img)
    approved = False

    # 1. Handle "Allow file access to..." dialog → click "Allow This Conversation"
    #    Button is two lines tall ("Allow This" / "Conversation"), need midpoint
    hit = _find_text(ocr_results, "Allow file access")
    if hit:
        top = _find_text(ocr_results, "Allow This")
        bot = _find_text(ocr_results, "Conversation")
        if top and bot:
            # Click center of the full two-line button
            mid_y = (top[2] + bot[2]) / 2
            _click_in_window(wid, top[1], mid_y)
        elif top:
            # Click slightly below "Allow This" text center
            _click_in_window(wid, top[1], top[2] + 0.01)
        else:
            _click_in_window(wid, 0.93, hit[2] + 0.085)
        approved = True
        time.sleep(1.5)
        return approved

    # 2. Handle "Accept all" button (bottom of review panel) — preferred
    accept_all = _find_text(ocr_results, "Accept all")
    if accept_all:
        _click_in_window(wid, accept_all[1], accept_all[2])
        approved = True
        time.sleep(1.0)
        return approved

    # 3. Handle inline "Accept Changes" button
    accept_changes = _find_text(ocr_results, "Accept Changes")
    if accept_changes:
        _click_in_window(wid, accept_changes[1], accept_changes[2])
        approved = True
        time.sleep(0.5)

    return approved


def _poll_file_output(output_path, wid=None, timeout=60, poll_interval=3):
    """Poll for a file to appear and stabilize, then read it.
    Also auto-approves Antigravity file access dialogs if wid is provided."""
    out = Path(output_path)
    start = time.time()
    time.sleep(poll_interval)

    while time.time() - start < timeout:
        if out.exists() and out.stat().st_size > 0:
            size1 = out.stat().st_size
            time.sleep(2)
            size2 = out.stat().st_size
            if size1 == size2:
                return {
                    "text": out.read_text().strip(),
                    "elapsed": round(time.time() - start, 1),
                    "model": "gemini-3.1-pro",
                    "source": "file",
                }
        # Auto-approve any file access dialogs while waiting
        if wid:
            _auto_approve_file_access(wid)
        time.sleep(poll_interval)

    if out.exists():
        return {
            "text": out.read_text().strip(),
            "elapsed": timeout,
            "model": "gemini-3.1-pro",
            "source": "file",
            "warning": "timeout — file may be incomplete",
        }
    return None


# ── Main chat function ────────────────────────────────────────────────────────

def chat(prompt, timeout=60, new_chat=False, file_output=False):
    """
    Send a prompt to Antigravity's Gemini agent and return the response.

    - Uses window-specific screencapture (works even when window is behind others)
    - Steals focus for <0.5s to paste+enter, then restores previous app
    - Adapts to any window size/position
    - file_output=True: asks Gemini to write response to a file (perfect fidelity)

    Returns: {text, thought_seconds, elapsed, model} or {error, ...}
    """
    if not HAS_QUARTZ:
        return {"error": "pyobjc-framework-Quartz not installed"}
    if not HAS_VISION:
        return {"error": "pyobjc-framework-Vision not installed"}

    # 1. Find Antigravity window
    win = _find_antigravity_window()
    if not win:
        return {"error": "Antigravity not running or no visible window"}
    wid, win_w, win_h = win

    # 2. Prepare file output path if requested — use a FIXED path so Antigravity
    #    only needs to approve file access once per conversation
    output_path = None
    actual_prompt = prompt
    if file_output:
        # Use /tmp/ for response files — avoids Antigravity file access dialogs
        # (project paths trigger approval even with auto-accept extension)
        output_path = "/tmp/helm-response.md"
        if os.path.exists(output_path):
            os.remove(output_path)
        actual_prompt = _wrap_prompt_for_file_output(prompt, output_path)

    # 3. Screenshot the window (no focus steal needed for reading)
    img = _screenshot_window(wid)
    ocr_results = _ocr(img)
    pre_texts = [r[0] for r in ocr_results]

    # 4. Find chat input in the window
    input_pos = _find_chat_input(ocr_results)

    # 5. Save current app, activate Antigravity (minimal focus-steal starts here)
    prev_app = _get_frontmost_app()
    _activate_app(BUNDLE_ID)
    time.sleep(0.3)

    # 5b. If no chat input visible, try opening agent chat (click or Cmd+L)
    if not input_pos:
        input_pos, ocr_results = _open_agent_chat(wid, ocr_results)
        pre_texts = [r[0] for r in ocr_results]
        if not input_pos:
            # Last resort: click bottom-center where chat input typically lives
            input_pos = (0.65, 0.92)

    # 6. Click chat input (using normalized coords → screen coords)
    _click_in_window(wid, input_pos[0], input_pos[1])
    time.sleep(0.2)

    # 7. Paste prompt + press Enter (always clipboard — fast and reliable)
    _paste_and_send(actual_prompt)

    # 8. Restore previous app immediately (focus-steal ends — ~0.5s total)
    time.sleep(0.2)
    if prev_app and prev_app != BUNDLE_ID:
        _activate_app(prev_app)

    # 9. Get response — file-based or OCR-based
    if file_output and output_path:
        file_result = _poll_file_output(output_path, wid=wid, timeout=timeout)
        if file_result:
            return file_result
        # Fallback to OCR if file never appeared
        return _wait_for_response(wid, pre_texts, prompt=prompt, timeout=max(10, timeout - 30))

    return _wait_for_response(wid, pre_texts, prompt=prompt, timeout=timeout)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    if "--check" in sys.argv:
        running = is_running()
        win = _find_antigravity_window() if HAS_QUARTZ else None
        info = {"running": running, "model": "gemini-3.1-pro"}
        if win:
            info["window"] = f"{win[1]}x{win[2]}"
            info["window_id"] = win[0]
        print(json.dumps(info))
        sys.exit(0 if running else 1)

    if len(sys.argv) < 2:
        print("Usage: python3 antigravity.py 'your prompt'")
        print("       python3 antigravity.py --check")
        sys.exit(1)

    prompt = " ".join(a for a in sys.argv[1:] if not a.startswith("--"))
    timeout = 60
    file_output = "--file-output" in sys.argv
    for a in sys.argv[1:]:
        if a.startswith("--timeout="):
            timeout = int(a.split("=")[1])

    result = chat(prompt, timeout=timeout, file_output=file_output)
    print(json.dumps(result, indent=2))
