"""Wait until the live site is awake, then ask it a question about a sample photo.

    python tools/check_live.py [address]

Without an address, Modal is asked where the site is.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PHOTO = Path(__file__).parent.parent / "sample_images" / "coffee.png"
PATIENCE = 180  # seconds


def call(url: str, body: bytes | None = None, kind: str = "application/json") -> bytes:
    request = urllib.request.Request(url, body, {"Content-Type": kind})
    with urllib.request.urlopen(request, timeout=120) as reply:
        return reply.read()


def wait_until_ready(site: str) -> None:
    start = time.monotonic()
    while time.monotonic() - start < PATIENCE:
        try:
            status = json.loads(call(f"{site}/api/status"))
        except (urllib.error.URLError, TimeoutError) as exc:
            print("no answer yet:", exc)
        else:
            if status["error"]:
                sys.exit(f"The model could not be loaded: {status['error']}")
            if status["ready"]:
                print(
                    f"Ready after {time.monotonic() - start:.0f} s, running on {status['device']}"
                )
                return
        time.sleep(3)
    sys.exit(f"The site was not ready within {PATIENCE} s.")


def main() -> None:
    if len(sys.argv) > 1:
        site = sys.argv[1].rstrip("/")
    else:
        import modal

        site = modal.Function.from_name("eyewitness", "web").get_web_url().rstrip("/")
    print("Site:", site)
    wait_until_ready(site)
    photo = json.loads(call(f"{site}/api/photos", PHOTO.read_bytes(), "image/png"))["photo"]
    question = json.dumps({"photo": photo, "question": "what is in the cup?"}).encode()
    start = time.monotonic()
    events = [json.loads(line) for line in call(f"{site}/api/ask", question).splitlines()]
    print(f"Answered in {time.monotonic() - start:.1f} s:", events)
    if [event["type"] for event in events] != ["answer", "check"]:
        sys.exit("The answer did not arrive in full.")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as file:
            file.write(f"Live at {site}\n")


if __name__ == "__main__":
    main()
