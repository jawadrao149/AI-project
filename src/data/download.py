"""
Data download module for EPL match data from football-data.co.uk.
"""
from pathlib import Path
import logging
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season_code}/E0.csv"

# Seasons from 2000/01 (0001) to 2025/26 (2526) inclusive.
# 2026/27 (2627) is the current incomplete season and is excluded.
SEASONS = [
    f"{str(y)[-2:]}{str(y + 1)[-2:]}"
    for y in range(2000, 2026)
]


def download_season(season_code: str, raw_dir: Path, force: bool = False) -> Path:
    """Download a single season CSV file if not already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_file = raw_dir / f"{season_code}.csv"
    if out_file.exists() and not force:
        logger.info("File already exists, skipping: %s", out_file)
        return out_file

    url = BASE_URL.format(season_code=season_code)
    logger.info("Downloading %s -> %s", url, out_file)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()

    # Save raw bytes without modifying anything
    with open(out_file, "wb") as f:
        f.write(resp.content)

    logger.info("Downloaded %s (%d bytes)", out_file.name, len(resp.content))
    return out_file


def download_all_seasons(raw_dir: str | Path = "data/raw", force: bool = False) -> list[Path]:
    """Download all EPL seasons from 2000/01 to 2025/26 inclusive."""
    raw_path = Path(raw_dir)
    downloaded = []
    for code in SEASONS:
        p = download_season(code, raw_path, force=force)
        downloaded.append(p)
    return downloaded


if __name__ == "__main__":
    download_all_seasons()
