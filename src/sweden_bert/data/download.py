"""Download raw files when they are missing locally."""

import logging
import shutil
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

log = logging.getLogger(__name__)


def download_remote_file(url: str, filename: str, dest_dir: Path) -> Path:
    dest = dest_dir / filename
    if dest.exists():
        log.info(f"{filename} already downloaded")
        return dest

    dest_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"downloading {url}")
    with TemporaryDirectory(dir=dest_dir) as staging_dir:
        partial = Path(staging_dir) / filename
        with urllib.request.urlopen(url) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        partial.replace(dest)
    return dest
