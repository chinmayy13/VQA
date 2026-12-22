import http.server
import io
import threading

import pytest
from PIL import Image

from vqa import images
from vqa.images import ImageError, load_image


def png(size=(8, 8), color="red") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/move":
                self.send_response(302)
                self.send_header("Location", "/ok")
            elif self.path == "/loop":
                self.send_response(302)
                self.send_header("Location", "/loop")
            else:
                self.send_response(200 if self.path in ("/ok", "/page") else 404)
            self.end_headers()
            self.wfile.write(png() if self.path == "/ok" else b"<html>")

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def test_url_and_redirect(server):
    assert load_image(f"{server}/ok").size == (8, 8)
    assert load_image(f"{server}/move").size == (8, 8)


@pytest.mark.parametrize(
    ("path", "message"), [("/none", "404"), ("/loop", "too many"), ("/page", "not an image")]
)
def test_url_errors(server, path, message):
    with pytest.raises(ImageError, match=message):
        load_image(server + path)


def test_download_limit(server, monkeypatch):
    monkeypatch.setattr(images, "MAX_BYTES", 10)
    with pytest.raises(ImageError, match="larger"):
        load_image(f"{server}/ok")


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "10.0.0.5", "169.254.169.254", "[::1]", "[::ffff:127.0.0.1]", "2130706433"],
)
def test_private_addresses_are_refused(host):
    with pytest.raises(ImageError, match="private"):
        load_image(f"http://{host}/x.png", allow_private=False)


def test_redirect_to_a_private_address_is_refused(server, monkeypatch):
    checked = []
    monkeypatch.setattr(images, "_require_public", checked.append)
    load_image(f"{server}/move", allow_private=False)
    assert checked == [f"{server}/move", f"{server}/ok"]


def test_bad_files(tmp_path):
    with pytest.raises(ImageError, match="No such"):
        load_image(tmp_path / "missing.png")
    (tmp_path / "bad.png").write_text("hello")
    with pytest.raises(ImageError, match="not an image"):
        load_image(tmp_path / "bad.png")
    (tmp_path / "cut.png").write_bytes(png((300, 300))[:120])
    with pytest.raises(ImageError, match="not an image"):
        load_image(tmp_path / "cut.png")


def test_iphone_photos_open(tmp_path):
    Image.new("RGB", (64, 48), "red").save(tmp_path / "photo.heic", quality=90)
    image = load_image(tmp_path / "photo.heic")
    assert image.size == (64, 48)
    assert image.getpixel((30, 20))[0] > 200


def test_transparent_becomes_white_and_large_is_reduced():
    assert load_image(Image.new("RGBA", (4, 4), (0, 0, 0, 0))).getpixel((0, 0)) == (255,) * 3
    assert load_image(Image.new("RGB", (3000, 1500))).size == (1024, 512)


def test_phone_photos_are_turned_upright(tmp_path):
    image = Image.new("RGB", (20, 10))
    exif = image.getexif()
    exif[0x0112] = 6
    image.save(tmp_path / "phone.jpg", exif=exif)
    assert load_image(tmp_path / "phone.jpg").size == (10, 20)
