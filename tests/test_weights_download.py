"""The weights download never leaves a half-written weights file where the model loader looks for it.

The loader takes any file with the weights' name as complete. A half-written one makes another process that loads the
model at the same time fail ("truncated file"), and after a killed download every later run fails the same way.
"""

import hashlib
import http.server
import os
import stat
import threading
import time
from types import SimpleNamespace

import pystow
import pytest

from decimer_segmentation import decimer_segmentation as ds

PAYLOAD = os.urandom(64 * 1024)


def refuse(*args):
    raise PermissionError(args[-1])


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A local web server for the weights. Halfway through a download it lists the weights folder."""
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYSTOW_HOME", str(tmp_path))  # where pystow.ensure() saved the weights before
    folder = tmp_path / "DECIMER-Segmentation_model"
    state = SimpleNamespace(folder=folder, weights=folder / ds.MODEL_FILENAME, requests=0, halfway=None,
                            at_halfway=lambda: None)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            state.requests += 1
            if self.path.startswith("/missing/"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(PAYLOAD)))
            self.end_headers()
            half = len(PAYLOAD) // 2
            self.wfile.write(PAYLOAD[:half])
            self.wfile.flush()
            deadline = time.monotonic() + 10
            while not os.listdir(folder) and time.monotonic() < deadline:  # until the client has opened its file
                time.sleep(0.005)
            state.halfway = sorted(os.listdir(folder))
            state.at_halfway()
            self.wfile.write(PAYLOAD[half:])

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    state.missing_url = f"{base}/missing/{ds.MODEL_FILENAME}"

    def download(url=f"{base}/{ds.MODEL_FILENAME}", verbose=0, **kwargs):
        return ds.download_trained_weights(url, str(folder), verbose=verbose, **kwargs)

    state.download = download
    yield state
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("md5", [None, hashlib.md5(PAYLOAD).hexdigest()], ids=["no checksum", "right checksum"])
def test_the_weights_file_appears_only_when_complete(server, md5):
    path = server.download(md5=md5)

    assert server.halfway and ds.MODEL_FILENAME not in server.halfway  # something is written, but not as the weights
    assert path == str(server.weights)
    assert server.weights.read_bytes() == PAYLOAD
    assert os.listdir(server.folder) == [ds.MODEL_FILENAME]  # no temporary file is left


def test_the_weights_file_gets_the_usual_permissions(server):
    """A cache shared by several users must stay readable: the file gets the umask's mode, as any new file."""
    umask = os.umask(0)
    os.umask(umask)

    assert stat.S_IMODE(os.stat(server.download()).st_mode) == 0o666 & ~umask


def test_existing_weights_are_not_downloaded_again(server):
    server.folder.mkdir()
    server.weights.write_bytes(b"weights from before")

    assert server.download() == str(server.weights)
    assert server.requests == 0
    assert server.weights.read_bytes() == b"weights from before"


def test_a_failed_download_leaves_no_file(server):
    with pytest.raises(Exception):
        server.download(server.missing_url)

    assert os.listdir(server.folder) == []


def test_a_failed_rename_leaves_no_temporary_file(server, monkeypatch):
    monkeypatch.setattr(ds.os, "replace", refuse)
    with pytest.raises(PermissionError):
        server.download()

    assert os.listdir(server.folder) == []


def test_weights_put_in_place_by_another_process_win_over_a_failed_rename(server, monkeypatch):
    """Windows cannot replace a file that another process has open: that process downloaded the weights first."""
    server.at_halfway = lambda: server.weights.write_bytes(b"weights of the other process")
    monkeypatch.setattr(ds.os, "replace", refuse)

    assert server.download() == str(server.weights)
    assert server.weights.read_bytes() == b"weights of the other process"
    assert os.listdir(server.folder) == [ds.MODEL_FILENAME]


def test_a_download_with_the_wrong_checksum_leaves_no_file(server):
    """A wrong body (for example a login page sent with status 200) never becomes the weights."""
    with pytest.raises(pystow.utils.HexDigestError):
        server.download(md5="0" * 32)

    assert os.listdir(server.folder) == []


def test_a_cleanup_error_does_not_hide_the_download_error(server, monkeypatch):
    monkeypatch.setattr(ds.os, "remove", refuse)
    with pytest.raises(Exception) as raised:
        server.download(server.missing_url)

    assert not isinstance(raised.value, PermissionError)


def test_the_download_prints_nothing_and_names_the_weights_in_its_progress_bar(server, capsys):
    server.download(verbose=1)
    out, err = capsys.readouterr()

    assert out == ""  # the package only logs
    assert f"Downloading {ds.MODEL_FILENAME}" in err
    assert ".part" not in err


def test_verbose_0_shows_no_progress_bar(server, capsys):
    server.download()

    assert capsys.readouterr() == ("", "")
