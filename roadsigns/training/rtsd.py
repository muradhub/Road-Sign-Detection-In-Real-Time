"""Access to RTSD (Russian Traffic Sign Dataset, Kaggle ``watchman/rtsd-dataset``) without downloading all 18 GB.

Kaggle serves the dataset as one zip behind a signed Google Cloud Storage URL that supports HTTP range requests.
:class:`RemoteZip` reads only the zip's central directory and then exactly the frames that are needed (about 3 GB
for a full training run instead of 18 GB). :class:`LocalZip` offers the same interface for a downloaded copy.

Credentials are looked up in this order: environment variables, then Google Colab secrets (the key panel in the
left sidebar, with "Notebook access" switched on), then ``~/.kaggle``. They never appear in commands, logs or
error messages.
"""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import threading
import time
import zipfile
import zlib
from pathlib import Path

import requests

KAGGLE_DATASET = ("watchman", "rtsd-dataset", 3)  # owner, slug, version
KAGGLE_LEGACY_URL = "https://www.kaggle.com/api/v1/datasets/download/watchman/rtsd-dataset?datasetVersionNumber=3"
FRAME_PREFIX = "rtsd-frames/rtsd-frames/"
ANNOTATION_FILES = ("train_anno.json", "val_anno.json")

_thread_local = threading.local()


def _http() -> requests.Session:
    """One pooled HTTP session per thread, with retries on transient errors."""
    session = getattr(_thread_local, "session", None)
    if session is None:
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        session = requests.Session()
        retry = Retry(total=6, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET", "HEAD"))
        session.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=2, pool_maxsize=4))
        _thread_local.session = session
    return session


# --------------------------------------------------------------------------------------------- credentials
def _read_secret(name: str, notes: list[str]) -> str | None:
    """Environment variable, else Google Colab secret."""
    value = os.environ.get(name)
    if not value and "google.colab" in sys.modules:
        try:
            from google.colab import userdata

            value = userdata.get(name)
        except Exception as e:  # secret missing or notebook access not granted
            notes.append(f"secret {name}: {type(e).__name__}")
    return value.strip() if value else None


def _kaggle_credentials(notes: list[str]) -> list[tuple[str, dict, str]]:
    """All Kaggle credentials found, as ``[(label, kagglesdk_kwargs, curl_config)]``.

    Supports the current API tokens (``KGAT_...``, Bearer auth) and legacy ``kaggle.json`` username + key
    (Basic auth), from the same sources as Kaggle's own ``kagglehub``.
    """
    token, token_name, token_notes = None, None, []
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_API_KEY", "KAGGLE_TOKEN"):
        token = _read_secret(name, token_notes)
        if token:
            token_name = name
            break
    token_file = Path.home() / ".kaggle" / "access_token"
    if not token and token_file.exists():
        token, token_name = token_file.read_text().strip(), "~/.kaggle/access_token"

    legacy_notes: list[str] = []
    user, key = _read_secret("KAGGLE_USERNAME", legacy_notes), _read_secret("KAGGLE_KEY", legacy_notes)
    config = Path.home() / ".kaggle" / "kaggle.json"
    if not (user and key) and config.exists():
        data = json.loads(config.read_text())
        user, key = data.get("username"), data.get("key")
    if not token and key and key.startswith("KGAT_"):  # new-style token stored as KAGGLE_KEY
        token, token_name = key, "KAGGLE_KEY (token)"

    found = []
    if token:
        found.append((token_name, {"api_token": token}, f'header = "Authorization: Bearer {token}"\n'))
    if user and key and not key.startswith("KGAT_"):
        found.append(("KAGGLE_USERNAME + KAGGLE_KEY", {"username": user, "password": key}, f'user = "{user}:{key}"\n'))
    if not found:
        notes.append("no Kaggle credentials found (" + "; ".join(token_notes[:1] + legacy_notes[:1]) + ")")
    return found


def _sdk_download_url(sdk_kwargs: dict) -> str:
    """Signed URL from Kaggle's current API (the one ``kagglehub`` uses). Only the redirect target is read."""
    try:
        from kagglesdk import KaggleClient, KaggleEnv
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglesdk"], check=False)
        from kagglesdk import KaggleClient, KaggleEnv
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

    request = ApiDownloadDatasetRequest()
    request.owner_slug, request.dataset_slug, request.dataset_version_number = KAGGLE_DATASET
    with KaggleClient(env=KaggleEnv.PROD, **sdk_kwargs) as client:
        response = client.datasets.dataset_api_client.download_dataset(request)
        try:
            return response.url
        finally:
            response.close()


def kaggle_signed_url() -> str:
    """Signed download URL of the RTSD zip (valid for about 72 hours).

    Tries the legacy API anonymously, then Kaggle's current API anonymously and with each credential found, then
    the legacy API with credentials.
    """
    def is_signed(url: str) -> bool:
        return url.startswith("http") and "kaggle.com" not in url.split("/")[2]

    def legacy(curl_config: str = "") -> tuple[str, str]:
        # curl reads the auth header from stdin (-K -), so secrets never show up in the process list.
        result = subprocess.run(["curl", "-s", "-K", "-", "-o", os.devnull, "-w", "%{http_code} %{redirect_url}",
                                 KAGGLE_LEGACY_URL], input=curl_config, capture_output=True, text=True, timeout=120)
        code, _, url = result.stdout.strip().partition(" ")
        return code, url

    notes: list[str] = []
    tried: list[str] = []
    code, url = legacy()
    tried.append(f"anonymous: HTTP {code}")
    if is_signed(url):
        return url
    for label, sdk_kwargs, curl_config in [("anonymous", {}, None)] + _kaggle_credentials(notes):
        try:
            url = _sdk_download_url(sdk_kwargs)
            if is_signed(url):
                return url
            tried.append(f"{label} (api.kaggle.com): no redirect")
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            tried.append(f"{label} (api.kaggle.com): {f'HTTP {status}' if status else type(e).__name__}")
        if curl_config:
            code, url = legacy(curl_config)
            if is_signed(url):
                return url
            tried.append(f"{label} (legacy API): HTTP {code}")
    raise RuntimeError(
        "Kaggle returned no download link for RTSD (" + "; ".join(tried + notes) + ").\n"
        "Fix: kaggle.com > Settings > API > 'Generate New Token'. In Colab, open the Secrets panel (key icon, left "
        "sidebar) > 'Add new secret': name KAGGLE_API_TOKEN, value = the token, and switch 'Notebook access' on. "
        "A legacy kaggle.json works too, as the secrets KAGGLE_USERNAME and KAGGLE_KEY. "
        "401/403 = token rejected (generate a new one); 404 everywhere = open the dataset page on kaggle.com once "
        "while logged in.")


# --------------------------------------------------------------------------------------------- zip access
class _RangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP range requests, so :mod:`zipfile` can parse the remote directory."""

    def __init__(self, remote: RemoteZip):
        self.remote, self.pos = remote, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else (self.pos + offset if whence == 1 else self.remote.size + offset)
        return self.pos

    def readinto(self, buffer) -> int:
        if self.pos >= self.remote.size:
            return 0
        data = self.remote.get_range(self.pos, min(self.pos + len(buffer), self.remote.size) - 1)
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


class RemoteZip:
    """Random access to members of a remote zip file.

    Args:
        url_factory: callable returning a (fresh) signed URL. It is called again when the URL expires.
    """

    def __init__(self, url_factory):
        self.url_factory, self.url, self.lock = url_factory, url_factory(), threading.Lock()
        self.size = int(_http().head(self.url, timeout=60).headers["Content-Length"])
        archive = zipfile.ZipFile(io.BufferedReader(_RangeFile(self), buffer_size=1 << 20))
        self.infos = {info.filename: info for info in archive.infolist()}

    def get_range(self, start: int, end: int) -> bytes:
        """Bytes ``start..end`` (inclusive) of the remote file."""
        status = None
        for attempt in range(5):
            response = _http().get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            status = response.status_code
            if status == 206:
                return response.content
            if status in (400, 401, 403):  # signed URL expired -> get a fresh one
                with self.lock:
                    self.url = self.url_factory()
            else:
                time.sleep(1 + attempt)
        raise OSError(f"range request failed with HTTP {status}")

    def read(self, name: str) -> bytes:
        """Decompressed content of one member, verified against its CRC."""
        info = self.infos[name]
        # Local file header (30 bytes) + file name + extra field (usually short) + compressed data.
        guess_end = info.header_offset + 30 + len(info.filename.encode()) + 512 + info.compress_size
        blob = self.get_range(info.header_offset, min(guess_end, self.size - 1))
        name_len, extra_len = struct.unpack("<HH", blob[26:30])
        start = 30 + name_len + extra_len
        if start + info.compress_size > len(blob):  # unusually long extra field: fetch the rest
            blob = self.get_range(info.header_offset, info.header_offset + start + info.compress_size - 1)
        data = blob[start:start + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"unsupported compression {info.compress_type}")
        if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
            raise OSError(f"CRC mismatch: {name}")
        return data


class LocalZip:
    """Same interface as :class:`RemoteZip` for a downloaded zip (thread-safe: one handle per thread)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with zipfile.ZipFile(self.path) as archive:
            self.infos = {info.filename: info for info in archive.infolist()}

    def read(self, name: str) -> bytes:
        archive = getattr(_thread_local, "zip", None)
        if archive is None:
            archive = _thread_local.zip = zipfile.ZipFile(self.path)
        return archive.read(name)


def open_rtsd(access: str = "remote", work_dir: str | Path = ".") -> RemoteZip | LocalZip:
    """Open RTSD. ``access="remote"`` streams frames on demand; ``"download"`` fetches the full 18 GB zip once."""
    if access == "remote":
        return RemoteZip(kaggle_signed_url)
    if access != "download":
        raise ValueError(f"access must be 'remote' or 'download', not {access!r}")
    path = Path(work_dir) / "rtsd.zip"
    try:
        return LocalZip(path)
    except (OSError, zipfile.BadZipFile):
        print("downloading the full RTSD zip (18 GB, resumable) ...")
        subprocess.run(["curl", "-L", "-C", "-", "--retry", "10", "-o", str(path), kaggle_signed_url()], check=False)
        return LocalZip(path)


# --------------------------------------------------------------------------------------------- annotations
def load_annotations(archive) -> dict[str, dict]:
    """All RTSD labels: frame file name -> ``{"W", "H", "boxes": [(rtsd_class, x, y, w, h), ...]}``.

    Kaggle's own train/val split is ignored here (it leaks, see :mod:`roadsigns.training.splits`).
    """
    annotations: dict[str, dict] = {}
    for member in ANNOTATION_FILES:
        data = json.loads(archive.read(member))
        categories = {c["id"]: c["name"] for c in data["categories"]}
        images = {im["id"]: im for im in data["images"]}
        for im in data["images"]:
            annotations.setdefault(Path(im["file_name"]).name, {"W": im["width"], "H": im["height"], "boxes": []})
        for a in data["annotations"]:
            name = Path(images[a["image_id"]]["file_name"]).name
            annotations[name]["boxes"].append((categories[a["category_id"]], *a["bbox"]))
    return annotations


def list_frames(archive) -> list[str]:
    """File names of all dashcam frames in the zip (labelled and unlabelled)."""
    return sorted(n[len(FRAME_PREFIX):] for n in archive.infos if n.startswith(FRAME_PREFIX) and n.endswith(".jpg"))
