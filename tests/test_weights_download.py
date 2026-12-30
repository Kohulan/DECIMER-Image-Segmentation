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


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A local web server for the weights. Halfway through a download it lists the weights folder."""
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYSTOW_HOME", str(tmp_path))  # where downloads went before (pystow.ensure)
    state = SimpleNamespace(folder=tmp_path / "DECIMER-Segmentation_model", halfway=None)
    state.folder.mkdir()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/missing/"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(PAYLOAD)))
            self.end_headers()
            half = len(PAYLOAD) // 2
            self.wfile.write(PAYLOAD[:half])
            self.wfile.flush()
            time.sleep(0.5)  # the client has opened its output file and written the first half
            state.halfway = sorted(os.listdir(state.folder))
            self.wfile.write(PAYLOAD[half:])

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield state
    httpd.shutdown()
    httpd.server_close()


def test_the_weights_file_appears_only_when_complete(server):
    path = ds.download_trained_weights(f"{server.url}/{ds.MODEL_FILENAME}", str(server.folder), verbose=0)

    assert server.halfway and ds.MODEL_FILENAME not in server.halfway  # something is written, but not as the weights
    assert path == str(server.folder / ds.MODEL_FILENAME)
    assert (server.folder / ds.MODEL_FILENAME).read_bytes() == PAYLOAD
    assert os.listdir(server.folder) == [ds.MODEL_FILENAME]  # no temporary file is left


def test_the_weights_file_gets_the_usual_permissions(server):
    """A cache shared by several users must stay readable: the file gets the umask's mode, as any new file."""
    umask = os.umask(0)
    os.umask(umask)
    path = ds.download_trained_weights(f"{server.url}/{ds.MODEL_FILENAME}", str(server.folder), verbose=0)

    assert stat.S_IMODE(os.stat(path).st_mode) == 0o666 & ~umask


def test_a_failed_download_leaves_no_file(server):
    with pytest.raises(Exception):
        ds.download_trained_weights(f"{server.url}/missing/{ds.MODEL_FILENAME}", str(server.folder), verbose=0)

    assert os.listdir(server.folder) == []


def test_a_failed_rename_leaves_no_temporary_file(server, monkeypatch):
    def refuse(source, target):
        raise PermissionError(target)

    monkeypatch.setattr(ds.os, "replace", refuse)
    with pytest.raises(PermissionError):
        ds.download_trained_weights(f"{server.url}/{ds.MODEL_FILENAME}", str(server.folder), verbose=0)

    assert os.listdir(server.folder) == []


def test_weights_put_in_place_by_another_process_win_over_a_failed_rename(server, monkeypatch):
    """Windows cannot replace a file that another process has open: that process downloaded the weights first."""
    (server.folder / ds.MODEL_FILENAME).write_bytes(b"weights of the other process")

    def refuse(source, target):
        raise PermissionError(target)

    monkeypatch.setattr(ds.os, "replace", refuse)
    path = ds.download_trained_weights(f"{server.url}/{ds.MODEL_FILENAME}", str(server.folder), verbose=0)

    assert path == str(server.folder / ds.MODEL_FILENAME)
    assert (server.folder / ds.MODEL_FILENAME).read_bytes() == b"weights of the other process"
    assert os.listdir(server.folder) == [ds.MODEL_FILENAME]


def test_a_download_with_the_wrong_checksum_leaves_no_file(server):
    """A wrong body (for example a login page sent with status 200) never becomes the weights."""
    with pytest.raises(pystow.utils.HexDigestError):
        ds.download_trained_weights(f"{server.url}/{ds.MODEL_FILENAME}", str(server.folder), verbose=0, md5="0" * 32)

    assert os.listdir(server.folder) == []


def test_a_download_with_the_right_checksum_is_kept(server):
    md5 = hashlib.md5(PAYLOAD).hexdigest()
    path = ds.download_trained_weights(f"{server.url}/{ds.MODEL_FILENAME}", str(server.folder), verbose=0, md5=md5)

    assert (server.folder / ds.MODEL_FILENAME).read_bytes() == PAYLOAD
    assert path == str(server.folder / ds.MODEL_FILENAME)


def test_a_cleanup_error_does_not_hide_the_download_error(server, monkeypatch):
    def refuse(path):
        raise PermissionError(path)

    monkeypatch.setattr(ds.os, "remove", refuse)
    with pytest.raises(Exception) as raised:
        ds.download_trained_weights(f"{server.url}/missing/{ds.MODEL_FILENAME}", str(server.folder), verbose=0)

    assert not isinstance(raised.value, PermissionError)


def test_the_download_prints_nothing_and_names_the_weights_in_its_progress_bar(server, capsys):
    ds.download_trained_weights(f"{server.url}/{ds.MODEL_FILENAME}", str(server.folder), verbose=1)
    out, err = capsys.readouterr()

    assert out == ""  # the package only logs
    assert f"Downloading {ds.MODEL_FILENAME}:" in err or f"Downloading {ds.MODEL_FILENAME} " in err
    assert ".part" not in err


def test_verbose_0_shows_no_progress_bar(server, capsys):
    ds.download_trained_weights(f"{server.url}/{ds.MODEL_FILENAME}", str(server.folder), verbose=0)

    assert capsys.readouterr() == ("", "")
