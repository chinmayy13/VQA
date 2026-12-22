"""Load images from a path, a URL or a PIL image, with limits on what is accepted."""

from __future__ import annotations

import io
import ipaddress
import socket
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.request import getproxies, proxy_bypass

import requests
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 50_000_000
MAX_SIDE = 1024  # BLIP sees 384x384, so nothing is lost and later steps get faster
MAX_REDIRECTS = 5
TIMEOUT = (5, 20)
register_heif_opener()  # iPhone photos
_HEADERS = {"User-Agent": "vqa-project/1.0"}


class ImageError(ValueError):
    """The image could not be loaded. The message is safe to show to a user."""


def load_image(source: str | Path | Image.Image, *, allow_private: bool = True) -> Image.Image:
    """Return an upright RGB image no larger than MAX_SIDE.

    Set ``allow_private=False`` when the URL comes from someone else (a web app),
    so that they cannot make the server fetch addresses on its own network.
    """
    if isinstance(source, Image.Image):
        return _prepare(source)
    text = str(source).strip()
    if not text:
        raise ImageError("No image given.")
    if text.lower().startswith(("http://", "https://")):
        return read_image(_download(text, allow_private), text)
    path = Path(text).expanduser()
    if not path.is_file():
        raise ImageError(f"No such image file: {text}")
    if path.stat().st_size > MAX_BYTES:
        raise ImageError(f"The image is larger than {MAX_BYTES // 2**20} MB.")
    return read_image(path.read_bytes(), text)


def read_image(data: bytes, name: str = "the uploaded file") -> Image.Image:
    """Decode an image file that is already in memory."""
    try:
        return _prepare(Image.open(io.BytesIO(data)))
    except ImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ImageError(f"This is not an image that can be read: {name}") from exc


def _prepare(image: Image.Image) -> Image.Image:
    if image.width * image.height > MAX_PIXELS:
        raise ImageError(f"The image has more than {MAX_PIXELS // 10**6} million pixels.")
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        canvas = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(canvas, image)
    image = image.convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return image


def _download(url: str, allow_private: bool) -> bytes:
    # Redirects are followed by hand so that every hop is checked, not only the first.
    for _ in range(MAX_REDIRECTS + 1):
        if not allow_private:
            _require_public(url)
        try:
            with requests.get(
                url, headers=_HEADERS, timeout=TIMEOUT, stream=True, allow_redirects=False
            ) as reply:
                if reply.is_redirect:
                    url = urljoin(url, reply.headers["location"])
                    if urlsplit(url).scheme not in ("http", "https"):
                        raise ImageError("The URL redirects to something that is not a web page.")
                    continue
                if reply.status_code != 200:
                    raise ImageError(f"The server answered with status {reply.status_code}.")
                data = bytearray()
                for chunk in reply.iter_content(64 * 1024):
                    data += chunk
                    if len(data) > MAX_BYTES:
                        raise ImageError(f"The image is larger than {MAX_BYTES // 2**20} MB.")
                return bytes(data)
        except requests.RequestException as exc:
            raise ImageError(f"Could not download the image ({type(exc).__name__}).") from exc
    raise ImageError("The URL redirects too many times.")


def _require_public(url: str) -> None:
    parts = urlsplit(url)
    host = parts.hostname
    if not host:
        raise ImageError("The URL has no host name.")
    try:
        found = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        # Behind a proxy, this machine may have no DNS of its own; the proxy resolves the name.
        if parts.scheme in getproxies() and not proxy_bypass(host):
            return
        raise ImageError(f"Could not find the server {host}.") from exc
    for entry in found:
        address = ipaddress.ip_address(entry[4][0].split("%")[0])
        address = getattr(address, "ipv4_mapped", None) or address
        if not address.is_global or address.is_multicast:
            raise ImageError("URLs on a private network are not allowed.")
