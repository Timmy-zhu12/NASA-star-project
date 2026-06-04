#!/usr/bin/env python3
"""
IASC asteroid finder.

Automates the Astrometrica-style workflow used in the PDFs in this folder:

1. Load each 4-image FITS set.
2. Use the solved WCS in the FITS headers as the data reduction result.
3. Detect point sources in every image.
4. Remove fixed stars by comparing WCS-aligned positions.
5. Link remaining detections into straight, constant-speed tracklets.
6. Optionally query IMCCE SkyBoT to mark known solar-system objects.
7. Name unknown reportable objects with a 3-letter + 4-digit IASC designation.
8. Write an MPC-style report plus blink GIFs, cutouts, overlays and CSV QA files.

Runtime dependencies are intentionally small: numpy is required, Pillow is used for
image output. The SkyBoT lookup uses urllib from the standard library.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import shutil
import ssl
import subprocess
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover - handled at runtime
    Image = None
    ImageDraw = None
    ImageFont = None


SKYBOT_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
FIND_ORB_WEB_URL = "https://www.projectpluto.com/cgi-bin/fo/fo_serve.cgi"
FIND_ORB_PAGE_URL = "https://www.projectpluto.com/fo.htm"
FIND_ORB_OUTPUT_FILES = ("total.json", "elements.txt", "mpc_fmt.txt", "errors.txt", "debug.txt")
UTC = dt.timezone.utc


@dataclass
class Config:
    root: Path
    output_root: Path
    prefix: str = "ZXT"
    obs_code: str = "auto"
    observer_names: str = "J. Bulger, T. Lowe, A. Schultz, M. Willman"
    measurer_names: str = "T. Vorobjov, PS1 Science Consortium"
    tel_line: str = "1.8-m f/4.4 Ritchey-Chretien + CCD"
    net_line: str = "Gaia DR1"
    batch_label: str = "5.22第二批"
    submission_docx_name: str = "沪中天联IASC疑似目标汇总.docx"
    submission_txt_name: str = "沪中天联IASC疑似目标汇总.txt"
    # Threshold is applied to WCS-aligned residual images, not raw science frames.
    source_threshold: float = 8.5
    max_sources_per_frame: int = 9000
    min_observations: int = 3
    static_radius_px: float = 2.2
    link_radius_px: float = 4.0
    min_speed_px_hr: float = 2.0
    max_speed_px_hr: float = 350.0
    max_fit_rms_px: float = 2.4
    max_mag_span: float = 1.25
    max_roundness: float = 0.85
    min_radius_px: float = 0.35
    max_radius_px: float = 5.0
    known_mode: str = "auto"  # auto, on, off
    known_match_arcsec: float = 15.0
    skybot_timeout_s: float = 20.0
    static_star_sigma: float = 4.0
    artifact_dilate_px: int = 6
    detector_gap_margin_px: int = 10
    line_artifact_sigma: float = 10.0
    local_background: bool = True
    background_tile_px: int = 128
    local_noise_floor_ratio: float = 1.0
    high_noise_ratio: float = 4.0
    streak_mask: bool = True
    streak_sigma: float = 7.5
    streak_min_area_px: int = 16
    streak_min_length_px: float = 24.0
    streak_aspect_ratio: float = 5.5
    streak_dilate_px: int = 3
    min_positive_pixels: int = 4
    max_core_fraction: float = 0.78
    max_spike_sharpness: float = 14.0
    radiation_spike_radius_px: float = 0.82
    spacecraft_speed_px_hr: float = 300.0
    spacecraft_span_px: float = 45.0
    min_track_span_px: float = 2.5
    min_median_radius_px: float = 0.9
    min_median_positive_pixels: int = 8
    size_score_weight: float = 4.0
    positive_pixel_score_weight: float = 0.35
    span_score_weight: float = 0.35
    large_motion_span_px: float = 35.0
    large_motion_min_speed_px_hr: float = 40.0
    large_motion_max_fit_rms_px: float = 1.6
    large_motion_min_snr: float = 7.0
    large_motion_min_radius_px: float = 1.2
    large_motion_min_positive_pixels: int = 15
    large_motion_recovery: bool = True
    large_motion_recovery_threshold: float = 7.0
    large_motion_recovery_source_limit: int = 120
    large_motion_recovery_link_radius_px: float = 6.0
    large_motion_recovery_max_additions: int = 6
    large_motion_recovery_merge_px: float = 14.0
    large_motion_recovery_context_px: int = 16
    large_motion_recovery_max_artifact_fraction: float = 0.35
    direction_consensus: bool = True
    direction_min_tracks: int = 5
    direction_tolerance_deg: float = 35.0
    direction_cluster_fraction: float = 0.60
    direction_min_span_px: float = 4.0
    forced_measure_snr: float = 3.5
    residual_source_limit: int = 250
    threshold_step: float = 0.75
    max_dynamic_threshold: float = 15.0
    blink_size: int = 1100
    cutout_half_size: int = 48
    max_report_objects: int = 50
    orbit_backend: str = "auto"  # auto, web, local, observed, none
    find_orb_dir: Optional[Path] = None
    find_orb_url: str = FIND_ORB_WEB_URL
    find_orb_timeout_s: float = 20.0
    dry_run: bool = False
    dataset_limit: Optional[int] = None


@dataclass
class WCS2D:
    crpix1: float
    crpix2: float
    crval1: float
    crval2: float
    cd: np.ndarray

    @classmethod
    def from_header(cls, header: Dict[str, object]) -> Optional["WCS2D"]:
        required = ["CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2"]
        if not all(k in header for k in required):
            return None
        ctype1 = str(header.get("CTYPE1", "")).upper()
        ctype2 = str(header.get("CTYPE2", "")).upper()
        if "RA" not in ctype1 or "DEC" not in ctype2:
            return None

        if all(k in header for k in ["CD1_1", "CD1_2", "CD2_1", "CD2_2"]):
            cd = np.array(
                [
                    [float(header["CD1_1"]), float(header["CD1_2"])],
                    [float(header["CD2_1"]), float(header["CD2_2"])],
                ],
                dtype=float,
            )
        else:
            cdelt1 = float(header.get("CDELT1", 1.0))
            cdelt2 = float(header.get("CDELT2", 1.0))
            if all(k in header for k in ["PC1_1", "PC1_2", "PC2_1", "PC2_2"]):
                pc = np.array(
                    [
                        [float(header["PC1_1"]), float(header["PC1_2"])],
                        [float(header["PC2_1"]), float(header["PC2_2"])],
                    ],
                    dtype=float,
                )
                cd = np.diag([cdelt1, cdelt2]) @ pc
            else:
                crota = float(header.get("CROTA2", header.get("CROTA1", 0.0)))
                theta = math.radians(crota)
                cd = np.array(
                    [
                        [cdelt1 * math.cos(theta), -cdelt2 * math.sin(theta)],
                        [cdelt1 * math.sin(theta), cdelt2 * math.cos(theta)],
                    ],
                    dtype=float,
                )

        if abs(np.linalg.det(cd)) < 1e-16:
            return None

        return cls(
            crpix1=float(header["CRPIX1"]),
            crpix2=float(header["CRPIX2"]),
            crval1=float(header["CRVAL1"]),
            crval2=float(header["CRVAL2"]),
            cd=cd,
        )

    @property
    def pixel_scale_arcsec(self) -> float:
        sx = float(np.hypot(self.cd[0, 0], self.cd[1, 0]))
        sy = float(np.hypot(self.cd[0, 1], self.cd[1, 1]))
        return 3600.0 * (sx + sy) / 2.0

    def pixel_to_world(self, x: float, y: float) -> Tuple[float, float]:
        # FITS WCS CRPIX is 1-based; this program uses 0-based pixel centers.
        dx = np.array([x + 1.0 - self.crpix1, y + 1.0 - self.crpix2], dtype=float)
        xi_deg, eta_deg = self.cd @ dx
        xi = math.radians(float(xi_deg))
        eta = math.radians(float(eta_deg))
        ra0 = math.radians(self.crval1)
        dec0 = math.radians(self.crval2)

        denom = math.cos(dec0) - eta * math.sin(dec0)
        ra = ra0 + math.atan2(xi, denom)
        dec = math.atan2(
            math.sin(dec0) + eta * math.cos(dec0),
            math.sqrt(xi * xi + denom * denom),
        )
        return math.degrees(ra) % 360.0, math.degrees(dec)

    def world_to_pixel(self, ra_deg: float, dec_deg: float) -> Tuple[float, float]:
        ra0 = math.radians(self.crval1)
        dec0 = math.radians(self.crval2)
        ra = math.radians(ra_deg)
        dec = math.radians(dec_deg)
        dra = ((ra - ra0 + math.pi) % (2.0 * math.pi)) - math.pi

        cosc = (
            math.sin(dec0) * math.sin(dec)
            + math.cos(dec0) * math.cos(dec) * math.cos(dra)
        )
        if abs(cosc) < 1e-14:
            return float("nan"), float("nan")
        xi = math.cos(dec) * math.sin(dra) / cosc
        eta = (
            math.cos(dec0) * math.sin(dec)
            - math.sin(dec0) * math.cos(dec) * math.cos(dra)
        ) / cosc
        interm = np.array([math.degrees(xi), math.degrees(eta)], dtype=float)
        dx, dy = np.linalg.inv(self.cd) @ interm
        return float(dx + self.crpix1 - 1.0), float(dy + self.crpix2 - 1.0)


@dataclass
class FitsImage:
    path: Path
    header: Dict[str, object]
    data: np.ndarray
    wcs: WCS2D
    time: dt.datetime
    bg: float = 0.0
    sigma: float = 1.0

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def height(self) -> int:
        return int(self.data.shape[0])


@dataclass
class Detection:
    id: int
    frame: int
    x: float
    y: float
    rx: float
    ry: float
    ra: float
    dec: float
    flux: float
    peak: float
    snr: float
    mag_inst: float
    radius: float
    roundness: float
    core_fraction: float = 0.0
    positive_pixels: int = 0
    sharpness: float = 0.0
    local_noise_ratio: float = 1.0
    saturated: bool = False
    stationary: bool = False


@dataclass
class KnownObject:
    name: str
    ra_deg: float
    dec_deg: float
    vmag: Optional[float] = None


@dataclass
class Tracklet:
    detections: List[Detection]
    designation: str = ""
    score: float = 0.0
    fit_rms_px: float = 99.0
    speed_px_hr: float = 0.0
    mean_snr: float = 0.0
    min_snr: float = 0.0
    mag_span: float = 99.0
    track_span_px: float = 0.0
    motion_angle_deg: float = 0.0
    median_radius_px: float = 0.0
    median_positive_pixels: float = 0.0
    reportable: bool = False
    known_name: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    @property
    def is_known(self) -> bool:
        return bool(self.known_name)

    @property
    def frames(self) -> List[int]:
        return [d.frame for d in self.detections]


class SpatialIndex:
    def __init__(self, detections: Sequence[Detection], cell_size: float):
        self.cell_size = max(1.0, float(cell_size))
        self.cells: Dict[Tuple[int, int], List[Detection]] = {}
        for det in detections:
            if not (math.isfinite(det.rx) and math.isfinite(det.ry)):
                continue
            key = self._key(det.rx, det.ry)
            self.cells.setdefault(key, []).append(det)

    def _key(self, x: float, y: float) -> Tuple[int, int]:
        return int(math.floor(x / self.cell_size)), int(math.floor(y / self.cell_size))

    def query(self, x: float, y: float, radius: float) -> List[Detection]:
        if not (math.isfinite(x) and math.isfinite(y)):
            return []
        r = float(radius)
        cx, cy = self._key(x, y)
        span = int(math.ceil(r / self.cell_size)) + 1
        found: List[Detection] = []
        r2 = r * r
        for yy in range(cy - span, cy + span + 1):
            for xx in range(cx - span, cx + span + 1):
                for det in self.cells.get((xx, yy), []):
                    dx = det.rx - x
                    dy = det.ry - y
                    if dx * dx + dy * dy <= r2:
                        found.append(det)
        return found

    def nearest(self, x: float, y: float, radius: float) -> Optional[Detection]:
        best = None
        best_r2 = float(radius) * float(radius)
        for det in self.query(x, y, radius):
            r2 = (det.rx - x) ** 2 + (det.ry - y) ** 2
            if r2 < best_r2:
                best = det
                best_r2 = r2
        return best


def parse_fits_value(raw: str) -> object:
    value = raw.split("/", 1)[0].strip()
    if not value:
        return ""
    if value.startswith("'"):
        end = value.rfind("'")
        if end > 0:
            return value[1:end].strip()
        return value.strip("'").strip()
    if value in {"T", "F"}:
        return value == "T"
    try:
        cleaned = value.replace("D", "E")
        if any(ch in cleaned for ch in ".Ee"):
            return float(cleaned)
        return int(cleaned)
    except ValueError:
        return value


def read_fits_header(path: Path) -> Tuple[Dict[str, object], int]:
    header: Dict[str, object] = {}
    bytes_read = 0
    with path.open("rb") as f:
        while True:
            block = f.read(2880)
            if not block:
                raise ValueError(f"{path} has no FITS END card")
            bytes_read += len(block)
            for offset in range(0, len(block), 80):
                card = block[offset : offset + 80].decode("ascii", errors="replace")
                key = card[:8].strip()
                if key == "END":
                    return header, bytes_read
                if key and "=" in card[:10]:
                    header[key] = parse_fits_value(card[10:80])


def parse_time(value: object, exptime_s: float = 0.0) -> dt.datetime:
    if value is None:
        raise ValueError("missing DATE-OBS")
    text = str(value).strip().replace("Z", "+00:00")
    if "T" not in text and " " in text:
        text = text.replace(" ", "T", 1)
    when = dt.datetime.fromisoformat(text)
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return when.astimezone(UTC) + dt.timedelta(seconds=exptime_s / 2.0)


def read_fits(path: Path) -> FitsImage:
    header, data_offset = read_fits_header(path)
    bitpix = int(header.get("BITPIX", 0))
    naxis = int(header.get("NAXIS", 0))
    if naxis != 2:
        raise ValueError(f"{path} is not a 2D FITS image")
    width = int(header["NAXIS1"])
    height = int(header["NAXIS2"])
    dtype_map = {
        8: np.dtype(">u1"),
        16: np.dtype(">i2"),
        32: np.dtype(">i4"),
        -32: np.dtype(">f4"),
        -64: np.dtype(">f8"),
    }
    if bitpix not in dtype_map:
        raise ValueError(f"unsupported BITPIX={bitpix} in {path}")
    count = width * height
    with path.open("rb") as f:
        f.seek(data_offset)
        raw = f.read(count * dtype_map[bitpix].itemsize)
    arr = np.frombuffer(raw, dtype=dtype_map[bitpix], count=count)
    data = arr.reshape((height, width)).astype(np.float32)
    bscale = float(header.get("BSCALE", 1.0))
    bzero = float(header.get("BZERO", 0.0))
    if bscale != 1.0 or bzero != 0.0:
        data = data * bscale + bzero
    wcs = WCS2D.from_header(header)
    if wcs is None:
        raise ValueError(f"{path} does not contain a usable RA/DEC TAN WCS")
    exptime = float(header.get("EXPTIME", header.get("SHUTTIME", 0.0)) or 0.0)
    when = parse_time(header.get("DATE-OBS", header.get("DATE")), exptime)
    bg, sigma = robust_stats(data)
    return FitsImage(path=path, header=header, data=data, wcs=wcs, time=when, bg=bg, sigma=sigma)


def robust_stats(data: np.ndarray) -> Tuple[float, float]:
    sample = data[::4, ::4].astype(np.float64, copy=False).ravel()
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return 0.0, 1.0
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med)))
    sigma = 1.4826 * mad
    if not math.isfinite(sigma) or sigma <= 0:
        sigma = float(np.std(sample))
    if not math.isfinite(sigma) or sigma <= 0:
        sigma = 1.0
    return med, sigma


def smooth_coarse_grid(values: np.ndarray) -> np.ndarray:
    if values.shape[0] < 2 or values.shape[1] < 2:
        return values
    padded = np.pad(values, 1, mode="edge")
    out = np.empty_like(values)
    for y in range(values.shape[0]):
        for x in range(values.shape[1]):
            out[y, x] = float(np.median(padded[y : y + 3, x : x + 3]))
    return out


def local_background_model(data: np.ndarray, cfg: Config) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Return tile-wise background/noise maps for radiation-heavy residual frames."""
    global_bg, global_sigma = robust_stats(data)
    if not cfg.local_background:
        shape = data.shape
        return (
            np.full(shape, global_bg, dtype=np.float32),
            np.full(shape, global_sigma, dtype=np.float32),
            global_bg,
            global_sigma,
        )

    tile = max(32, int(cfg.background_tile_px))
    h, w = data.shape
    ny = int(math.ceil(h / tile))
    nx = int(math.ceil(w / tile))
    bg_grid = np.empty((ny, nx), dtype=np.float32)
    sigma_grid = np.empty((ny, nx), dtype=np.float32)
    for ty in range(ny):
        y0 = ty * tile
        y1 = min(h, y0 + tile)
        for tx in range(nx):
            x0 = tx * tile
            x1 = min(w, x0 + tile)
            local_bg, local_sigma = robust_stats(data[y0:y1, x0:x1])
            bg_grid[ty, tx] = local_bg
            sigma_grid[ty, tx] = max(local_sigma, global_sigma * cfg.local_noise_floor_ratio, 1e-6)

    bg_grid = smooth_coarse_grid(bg_grid)
    sigma_grid = smooth_coarse_grid(sigma_grid)
    bg_grid = np.maximum(bg_grid, global_bg)
    bg_map = np.repeat(np.repeat(bg_grid, tile, axis=0), tile, axis=1)[:h, :w]
    sigma_map = np.repeat(np.repeat(sigma_grid, tile, axis=0), tile, axis=1)[:h, :w]
    sigma_map = np.maximum(sigma_map, global_sigma * cfg.local_noise_floor_ratio).astype(np.float32, copy=False)
    return bg_map.astype(np.float32, copy=False), sigma_map, global_bg, global_sigma


def dilate_mask_box(mask: np.ndarray, radius: int) -> np.ndarray:
    radius = max(0, int(radius))
    if radius <= 0:
        return mask.copy()
    out = mask.copy()
    for dy in range(-radius, radius + 1):
        y_src0 = max(0, -dy)
        y_src1 = min(mask.shape[0], mask.shape[0] - dy)
        y_dst0 = max(0, dy)
        y_dst1 = min(mask.shape[0], mask.shape[0] + dy)
        for dx in range(-radius, radius + 1):
            x_src0 = max(0, -dx)
            x_src1 = min(mask.shape[1], mask.shape[1] - dx)
            x_dst0 = max(0, dx)
            x_dst1 = min(mask.shape[1], mask.shape[1] + dx)
            out[y_dst0:y_dst1, x_dst0:x_dst1] |= mask[y_src0:y_src1, x_src0:x_src1]
    return out


def component_shape(coords: Sequence[Tuple[int, int]]) -> Tuple[float, float]:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.shape[0] < 2:
        return 0.0, 1.0
    xs = arr[:, 1] - float(np.mean(arr[:, 1]))
    ys = arr[:, 0] - float(np.mean(arr[:, 0]))
    cov = np.array(
        [
            [float(np.mean(xs * xs)), float(np.mean(xs * ys))],
            [float(np.mean(xs * ys)), float(np.mean(ys * ys))],
        ],
        dtype=float,
    )
    eigvals = np.linalg.eigvalsh(cov)
    major = math.sqrt(max(float(eigvals[-1]), 0.0)) * 4.0
    minor = math.sqrt(max(float(eigvals[0]), 1e-6)) * 4.0
    return major, major / max(minor, 1e-6)


def detect_streak_artifacts(z: np.ndarray, base_mask: np.ndarray, cfg: Config) -> np.ndarray:
    """Find bright elongated components from satellites/spacecraft and mask them."""
    if not cfg.streak_mask:
        return np.zeros_like(base_mask, dtype=bool)
    strong = (z > cfg.streak_sigma) & ~base_mask
    if not np.any(strong):
        return np.zeros_like(base_mask, dtype=bool)

    h, w = strong.shape
    visited = np.zeros_like(strong, dtype=bool)
    streak = np.zeros_like(strong, dtype=bool)
    seed_ys, seed_xs = np.nonzero(strong)
    for sy, sx in zip(seed_ys, seed_xs):
        if visited[sy, sx] or not strong[sy, sx]:
            continue
        stack = [(int(sy), int(sx))]
        visited[sy, sx] = True
        coords: List[Tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            coords.append((y, x))
            for yy in range(max(0, y - 1), min(h, y + 2)):
                for xx in range(max(0, x - 1), min(w, x + 2)):
                    if not visited[yy, xx] and strong[yy, xx]:
                        visited[yy, xx] = True
                        stack.append((yy, xx))

        if len(coords) < cfg.streak_min_area_px:
            continue
        ys = [p[0] for p in coords]
        xs = [p[1] for p in coords]
        span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        major, aspect = component_shape(coords)
        if max(span, major) >= cfg.streak_min_length_px and aspect >= cfg.streak_aspect_ratio:
            for y, x in coords:
                streak[y, x] = True

    return dilate_mask_box(streak, cfg.streak_dilate_px)


def discover_dataset_dirs(root: Path) -> List[Path]:
    dirs = []
    for current, _, files in os.walk(root):
        if any(name.lower().endswith((".fit", ".fits", ".fts")) for name in files):
            dirs.append(Path(current))
    return sorted(dirs, key=lambda p: str(p).lower())


def sorted_fits_files(dataset_dir: Path) -> List[Path]:
    files = sorted(
        [
            p
            for p in dataset_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".fit", ".fits", ".fts"}
        ],
        key=lambda p: p.name.lower(),
    )

    def key(path: Path) -> Tuple[str, str]:
        try:
            header, _ = read_fits_header(path)
            return str(header.get("DATE-OBS", "")), path.name
        except Exception:
            return "", path.name

    return sorted(files, key=key)


def detect_sources(
    image: FitsImage,
    frame_index: int,
    ref_wcs: WCS2D,
    cfg: Config,
    id_start: int,
) -> Tuple[List[Detection], int]:
    data = image.data
    bg, sigma = image.bg, image.sigma
    z = (data - bg) / sigma
    if z.shape[0] < 5 or z.shape[1] < 5:
        return [], id_start

    core = z[1:-1, 1:-1]
    mask = core > cfg.source_threshold
    mask &= core >= z[:-2, 1:-1]
    mask &= core >= z[2:, 1:-1]
    mask &= core >= z[1:-1, :-2]
    mask &= core >= z[1:-1, 2:]
    mask &= core >= z[:-2, :-2]
    mask &= core >= z[:-2, 2:]
    mask &= core >= z[2:, :-2]
    mask &= core >= z[2:, 2:]

    edge = 8
    mask[:edge, :] = False
    mask[-edge:, :] = False
    mask[:, :edge] = False
    mask[:, -edge:] = False

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return [], id_start
    peak_snr = core[ys, xs]
    if ys.size > cfg.max_sources_per_frame:
        keep = np.argpartition(peak_snr, -cfg.max_sources_per_frame)[-cfg.max_sources_per_frame :]
        ys = ys[keep]
        xs = xs[keep]
        peak_snr = peak_snr[keep]

    # Work in original pixel coordinates after accounting for the 1-pixel core offset.
    xs = xs + 1
    ys = ys + 1
    order = np.argsort(peak_snr)[::-1]
    xs = xs[order]
    ys = ys[order]
    peak_snr = peak_snr[order]

    sat_level = float(np.percentile(data[::4, ::4], 99.98))
    sat_level = max(sat_level, 0.98 * float(np.max(data[::8, ::8])))
    detections: List[Detection] = []
    next_id = id_start
    yy_grid, xx_grid = np.mgrid[-3:4, -3:4]
    for x0, y0, snr0 in zip(xs, ys, peak_snr):
        x = int(x0)
        y = int(y0)
        if y - 3 < 0 or y + 4 > data.shape[0] or x - 3 < 0 or x + 4 > data.shape[1]:
            continue
        patch = data[y - 3 : y + 4, x - 3 : x + 4].astype(np.float64, copy=False)
        weights = np.clip(patch - bg, 0.0, None)
        flux = float(np.sum(weights))
        if flux <= 0:
            continue
        cx = float(x + np.sum(xx_grid * weights) / flux)
        cy = float(y + np.sum(yy_grid * weights) / flux)
        dx = (xx_grid + x - cx)
        dy = (yy_grid + y - cy)
        mxx = float(np.sum(dx * dx * weights) / flux)
        myy = float(np.sum(dy * dy * weights) / flux)
        radius = math.sqrt(max(0.0, mxx + myy))
        roundness = abs(mxx - myy) / max(mxx + myy, 1e-6)
        if radius < cfg.min_radius_px or radius > cfg.max_radius_px:
            continue
        if roundness > 0.97:
            # Keep slightly elongated trailed asteroids, reject extreme single-line defects.
            continue
        ra, dec = image.wcs.pixel_to_world(cx, cy)
        rx, ry = ref_wcs.world_to_pixel(ra, dec)
        peak = float(data[y, x])
        mag_inst = -2.5 * math.log10(max(flux, 1e-6))
        detections.append(
            Detection(
                id=next_id,
                frame=frame_index,
                x=cx,
                y=cy,
                rx=rx,
                ry=ry,
                ra=ra,
                dec=dec,
                flux=flux,
                peak=peak,
                snr=float(snr0),
                mag_inst=mag_inst,
                radius=radius,
                roundness=roundness,
                saturated=bool(peak >= sat_level),
            )
        )
        next_id += 1
    return detections, next_id


def mark_stationary_sources(detections_by_frame: List[List[Detection]], cfg: Config) -> None:
    indexes = [SpatialIndex(dets, cfg.static_radius_px) for dets in detections_by_frame]
    needed = max(2, len(detections_by_frame) - 2)
    for frame_idx, detections in enumerate(detections_by_frame):
        for det in detections:
            matches = 0
            for other_idx, index in enumerate(indexes):
                if other_idx == frame_idx:
                    continue
                if index.nearest(det.rx, det.ry, cfg.static_radius_px):
                    matches += 1
            det.stationary = matches >= needed


def align_images_to_reference(images: Sequence[FitsImage]) -> Tuple[List[np.ndarray], List[Tuple[float, float]]]:
    """Shift each image into the first image's sky frame using its WCS."""
    if Image is None:
        raise RuntimeError("Pillow is required for WCS residual alignment")
    ref = images[0]
    ref_ra, ref_dec = ref.wcs.pixel_to_world(ref.width / 2.0, ref.height / 2.0)
    ref_x, ref_y = ref.width / 2.0, ref.height / 2.0
    aligned: List[np.ndarray] = []
    shifts: List[Tuple[float, float]] = []
    for image in images:
        in_x, in_y = image.wcs.world_to_pixel(ref_ra, ref_dec)
        dx = in_x - ref_x
        dy = in_y - ref_y
        shifts.append((float(dx), float(dy)))
        pil = Image.fromarray(image.data.astype(np.float32), mode="F")
        shifted = pil.transform(
            (image.width, image.height),
            Image.Transform.AFFINE,
            (1, 0, dx, 0, 1, dy),
            resample=Image.Resampling.BILINEAR,
            fillcolor=float(image.bg),
        )
        aligned.append(np.asarray(shifted, dtype=np.float32))
    return aligned, shifts


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(max(0, int(radius))):
        out = (
            out
            | np.roll(out, 1, axis=0)
            | np.roll(out, -1, axis=0)
            | np.roll(out, 1, axis=1)
            | np.roll(out, -1, axis=1)
        )
    return out


def build_artifact_mask(images: Sequence[FitsImage], aligned: Sequence[np.ndarray], median_image: np.ndarray, cfg: Config) -> np.ndarray:
    """Mask fixed stars, CCD gaps and row/column residual artifacts."""
    h, w = median_image.shape
    bg, sigma = robust_stats(median_image)
    mask = ((median_image - bg) / sigma) > cfg.static_star_sigma
    mask = dilate_mask(mask, cfg.artifact_dilate_px)

    # Pan-STARRS cell gaps create very convincing false moving signatures. The
    # FITS headers expose the cell dimensions, so mask the expected seams.
    header = images[0].header
    cnx = int(header.get("CNAXIS1", 0) or 0)
    gapx = int(header.get("CELLGAP1", 0) or 0)
    cny = int(header.get("CNAXIS2", 0) or 0)
    gapy = int(header.get("CELLGAP2", 0) or 0)
    margin = cfg.detector_gap_margin_px
    if cnx > 0 and gapx > 0:
        n = 1
        while n * cnx + (n - 1) * gapx < w:
            start = n * cnx + (n - 1) * gapx - margin
            stop = n * cnx + n * gapx + margin
            mask[:, max(0, start) : min(w, stop)] = True
            n += 1
    if cny > 0 and gapy > 0:
        n = 1
        while n * cny + (n - 1) * gapy < h:
            start = n * cny + (n - 1) * gapy - margin
            stop = n * cny + n * gapy + margin
            mask[max(0, start) : min(h, stop), :] = True
            n += 1

    # Catch residual rows/columns from imperfect interpolation and detector seams.
    for aligned_image in aligned:
        residual = aligned_image - median_image
        rb, rs = robust_stats(residual)
        z_global = (residual - rb) / rs
        row_score = np.percentile(np.abs(z_global), 99, axis=1)
        row_med = float(np.median(row_score))
        row_mad = 1.4826 * float(np.median(np.abs(row_score - row_med)))
        row_limit = row_med + cfg.line_artifact_sigma * max(row_mad, 0.1)
        for y in np.where(row_score > row_limit)[0]:
            mask[max(0, y - 4) : min(h, y + 5), :] = True

        col_score = np.percentile(np.abs(z_global), 99, axis=0)
        col_med = float(np.median(col_score))
        col_mad = 1.4826 * float(np.median(np.abs(col_score - col_med)))
        col_limit = col_med + cfg.line_artifact_sigma * max(col_mad, 0.1)
        for x in np.where(col_score > col_limit)[0]:
            mask[:, max(0, x - 4) : min(w, x + 5)] = True

        bg_map, sigma_map, _, _ = local_background_model(residual, cfg)
        z_local = (residual - bg_map) / sigma_map
        mask |= detect_streak_artifacts(z_local, mask, cfg)

    edge = 10
    mask[:edge, :] = True
    mask[-edge:, :] = True
    mask[:, :edge] = True
    mask[:, -edge:] = True
    return mask


def detect_residual_sources(
    images: Sequence[FitsImage],
    aligned: Sequence[np.ndarray],
    median_image: np.ndarray,
    artifact_mask: np.ndarray,
    cfg: Config,
) -> Tuple[List[List[Detection]], float]:
    ref_wcs = images[0].wcs
    threshold = cfg.source_threshold
    yy_grid, xx_grid = np.mgrid[-3:4, -3:4]

    while True:
        detections_by_frame: List[List[Detection]] = []
        next_id = 1
        for frame_index, aligned_image in enumerate(aligned):
            residual = aligned_image - median_image
            bg_map, sigma_map, bg, sigma = local_background_model(residual, cfg)
            z = (residual - bg) / sigma
            core = z[1:-1, 1:-1]
            mask = core > threshold
            mask &= core >= z[:-2, 1:-1]
            mask &= core >= z[2:, 1:-1]
            mask &= core >= z[1:-1, :-2]
            mask &= core >= z[1:-1, 2:]
            mask &= core >= z[:-2, :-2]
            mask &= core >= z[:-2, 2:]
            mask &= core >= z[2:, :-2]
            mask &= core >= z[2:, 2:]
            mask &= ~artifact_mask[1:-1, 1:-1]

            ys, xs = np.nonzero(mask)
            if ys.size == 0:
                detections_by_frame.append([])
                continue
            xs = xs + 1
            ys = ys + 1
            peak_snr = core[ys - 1, xs - 1]
            if ys.size > cfg.max_sources_per_frame:
                keep = np.argpartition(peak_snr, -cfg.max_sources_per_frame)[-cfg.max_sources_per_frame :]
                xs = xs[keep]
                ys = ys[keep]
                peak_snr = peak_snr[keep]
            order = np.argsort(peak_snr)[::-1]

            detections: List[Detection] = []
            for x0, y0, snr0 in zip(xs[order], ys[order], peak_snr[order]):
                measured = measure_residual_at(
                    frame_index,
                    float(x0),
                    float(y0),
                    images,
                    residual,
                    bg,
                    ref_wcs,
                    next_id,
                    yy_grid,
                    xx_grid,
                    artifact_mask,
                    noise_sigma=float(sigma_map[int(y0), int(x0)]),
                    global_sigma=sigma,
                )
                if measured is None:
                    continue
                if measured.radius < cfg.min_radius_px or measured.radius > cfg.max_radius_px:
                    continue
                if measured.roundness > cfg.max_roundness:
                    continue
                if not passes_detection_quality(measured, cfg):
                    continue
                measured.snr = float(snr0)
                detections.append(measured)
                next_id += 1
            detections_by_frame.append(detections)

        max_count = max((len(dets) for dets in detections_by_frame), default=0)
        if max_count <= cfg.residual_source_limit or threshold >= cfg.max_dynamic_threshold:
            return detections_by_frame, threshold
        threshold = min(cfg.max_dynamic_threshold, threshold + cfg.threshold_step)


def measure_residual_at(
    frame_index: int,
    rx: float,
    ry: float,
    images: Sequence[FitsImage],
    residual: np.ndarray,
    bg: float,
    ref_wcs: WCS2D,
    det_id: int,
    yy_grid: np.ndarray,
    xx_grid: np.ndarray,
    artifact_mask: Optional[np.ndarray] = None,
    noise_sigma: float = 1.0,
    global_sigma: float = 1.0,
) -> Optional[Detection]:
    x = int(round(rx))
    y = int(round(ry))
    if y - 3 < 0 or y + 4 > residual.shape[0] or x - 3 < 0 or x + 4 > residual.shape[1]:
        return None
    if artifact_mask is not None and artifact_mask[y, x]:
        return None
    patch = residual[y - 3 : y + 4, x - 3 : x + 4].astype(np.float64, copy=False)
    weights = np.clip(patch - bg, 0.0, None)
    flux = float(np.sum(weights))
    if flux <= 0:
        return None
    cx = float(x + np.sum(xx_grid * weights) / flux)
    cy = float(y + np.sum(yy_grid * weights) / flux)
    dx = xx_grid + x - cx
    dy = yy_grid + y - cy
    mxx = float(np.sum(dx * dx * weights) / flux)
    myy = float(np.sum(dy * dy * weights) / flux)
    radius = math.sqrt(max(0.0, mxx + myy))
    roundness = abs(mxx - myy) / max(mxx + myy, 1e-6)
    ra, dec = ref_wcs.pixel_to_world(cx, cy)
    native_x, native_y = images[frame_index].wcs.world_to_pixel(ra, dec)
    peak = float(residual[y, x])
    core_flux = float(weights[3, 3])
    neighbor_weights = weights.copy()
    neighbor_weights[3, 3] = 0.0
    positive_neighbors = neighbor_weights[neighbor_weights > max(noise_sigma * 0.35, 1e-6)]
    positive_pixels = int(np.count_nonzero(weights > max(noise_sigma * 0.35, 1e-6)))
    neighbor_level = float(np.median(positive_neighbors)) if positive_neighbors.size else 0.0
    sharpness = core_flux / max(neighbor_level, 1e-6)
    mag_inst = -2.5 * math.log10(max(flux, 1e-6))
    return Detection(
        id=det_id,
        frame=frame_index,
        x=native_x,
        y=native_y,
        rx=cx,
        ry=cy,
        ra=ra,
        dec=dec,
        flux=flux,
        peak=peak,
        snr=0.0,
        mag_inst=mag_inst,
        radius=radius,
        roundness=roundness,
        core_fraction=core_flux / max(flux, 1e-6),
        positive_pixels=positive_pixels,
        sharpness=sharpness,
        local_noise_ratio=float(noise_sigma / max(global_sigma, 1e-6)),
        saturated=False,
        stationary=False,
    )


def passes_detection_quality(det: Detection, cfg: Config) -> bool:
    if det.local_noise_ratio > cfg.high_noise_ratio:
        return False
    if det.positive_pixels < cfg.min_positive_pixels:
        return False
    compact = det.radius <= cfg.radiation_spike_radius_px
    if compact and det.core_fraction >= cfg.max_core_fraction:
        return False
    if compact and det.sharpness >= cfg.max_spike_sharpness:
        return False
    return True


def force_missing_measurements(
    tracklets: Sequence[Tracklet],
    images: Sequence[FitsImage],
    aligned: Sequence[np.ndarray],
    median_image: np.ndarray,
    artifact_mask: np.ndarray,
    cfg: Config,
) -> None:
    """Measure a predicted point in a missing frame when three frames already agree."""
    if len(images) < 4:
        return
    yy_grid, xx_grid = np.mgrid[-3:4, -3:4]
    next_id = 1_000_000
    for track in tracklets:
        if len(track.detections) < cfg.min_observations or len(track.detections) >= len(images):
            continue
        ordered = sorted(track.detections, key=lambda d: d.frame)
        t0 = images[ordered[0].frame].time
        th = np.array([(images[d.frame].time - t0).total_seconds() / 3600.0 for d in ordered], dtype=float)
        xs = np.array([d.rx for d in ordered], dtype=float)
        ys = np.array([d.ry for d in ordered], dtype=float)
        if np.ptp(th) <= 0:
            continue
        vx, x0 = np.polyfit(th, xs, 1)
        vy, y0 = np.polyfit(th, ys, 1)
        existing = {d.frame for d in ordered}
        added: List[Detection] = []
        for frame_index in range(len(images)):
            if frame_index in existing:
                continue
            dt_hours = (images[frame_index].time - t0).total_seconds() / 3600.0
            pred_x = float(vx * dt_hours + x0)
            pred_y = float(vy * dt_hours + y0)
            residual = aligned[frame_index] - median_image
            bg_map, sigma_map, bg, sigma = local_background_model(residual, cfg)
            px_i = int(round(pred_x))
            py_i = int(round(pred_y))
            if py_i < 0 or py_i >= residual.shape[0] or px_i < 0 or px_i >= residual.shape[1]:
                continue
            det = measure_residual_at(
                frame_index,
                pred_x,
                pred_y,
                images,
                residual,
                bg,
                images[0].wcs,
                next_id,
                yy_grid,
                xx_grid,
                artifact_mask,
                noise_sigma=float(sigma_map[py_i, px_i]),
                global_sigma=sigma,
            )
            if det is None:
                continue
            det.snr = det.peak / sigma if sigma > 0 else 0.0
            if det.snr >= cfg.forced_measure_snr and det.roundness <= cfg.max_roundness and passes_detection_quality(det, cfg):
                added.append(det)
                next_id += 1
        if added:
            track.detections.extend(added)
            refit = fit_track(track.detections, [img.time for img in images], cfg)
            track.detections = refit.detections
            track.score = refit.score
            track.fit_rms_px = refit.fit_rms_px
            track.speed_px_hr = refit.speed_px_hr
            track.mean_snr = refit.mean_snr
            track.min_snr = refit.min_snr
            track.mag_span = refit.mag_span
            track.track_span_px = refit.track_span_px
            track.motion_angle_deg = refit.motion_angle_deg
            track.median_radius_px = refit.median_radius_px
            track.median_positive_pixels = refit.median_positive_pixels
            track.reportable = refit.reportable
            track.notes = refit.notes


def fit_track(detections: Sequence[Detection], times: Sequence[dt.datetime], cfg: Config) -> Tracklet:
    ordered = sorted(detections, key=lambda d: d.frame)
    t0 = times[ordered[0].frame]
    th = np.array([(times[d.frame] - t0).total_seconds() / 3600.0 for d in ordered], dtype=float)
    xs = np.array([d.rx for d in ordered], dtype=float)
    ys = np.array([d.ry for d in ordered], dtype=float)

    if len(ordered) >= 2 and np.ptp(th) > 0:
        vx, x0 = np.polyfit(th, xs, 1)
        vy, y0 = np.polyfit(th, ys, 1)
        pred_x = vx * th + x0
        pred_y = vy * th + y0
        residuals = np.hypot(xs - pred_x, ys - pred_y)
        fit_rms = float(np.sqrt(np.mean(residuals * residuals)))
        speed = float(math.hypot(vx, vy))
        track_span = float(math.hypot(float(xs[-1] - xs[0]), float(ys[-1] - ys[0])))
        motion_angle = (math.degrees(math.atan2(float(ys[-1] - ys[0]), float(xs[-1] - xs[0]))) + 360.0) % 360.0
    else:
        fit_rms = 99.0
        speed = 0.0
        track_span = 0.0
        motion_angle = 0.0

    mags = np.array([d.mag_inst for d in ordered], dtype=float)
    mag_span = float(np.max(mags) - np.min(mags)) if mags.size else 99.0
    mean_snr = float(np.mean([d.snr for d in ordered]))
    min_snr = float(np.min([d.snr for d in ordered]))
    max_roundness = float(np.max([d.roundness for d in ordered]))
    median_radius = float(np.median([d.radius for d in ordered]))
    median_positive_pixels = float(np.median([d.positive_pixels for d in ordered]))
    median_noise_ratio = float(np.median([d.local_noise_ratio for d in ordered]))
    compact_spikes = sum(
        1
        for d in ordered
        if d.radius <= cfg.radiation_spike_radius_px
        and (d.core_fraction >= cfg.max_core_fraction * 0.9 or d.sharpness >= cfg.max_spike_sharpness * 0.75)
    )
    score = (
        25.0 * len(ordered)
        + 2.0 * mean_snr
        + 2.5 * min_snr
        - 10.0 * fit_rms
        - 4.0 * max(0.0, mag_span - 0.4)
        - 0.01 * speed
        - 8.0 * max(0.0, median_noise_ratio - 1.5)
        + cfg.size_score_weight * max(0.0, median_radius - 1.0)
        + cfg.positive_pixel_score_weight * max(0.0, median_positive_pixels - cfg.min_median_positive_pixels)
        + cfg.span_score_weight * min(track_span, 30.0)
    )

    notes: List[str] = []
    if len(ordered) < cfg.min_observations:
        notes.append("too_few_points")
    if fit_rms > cfg.max_fit_rms_px:
        notes.append("not_straight")
    if speed < cfg.min_speed_px_hr:
        notes.append("too_slow")
    if speed > cfg.max_speed_px_hr:
        notes.append("too_fast")
    if track_span < cfg.min_track_span_px:
        notes.append("motion_span_too_small")
    if median_radius < cfg.min_median_radius_px or median_positive_pixels < cfg.min_median_positive_pixels:
        notes.append("too_compact_for_reliable_psf")
    if mag_span > cfg.max_mag_span:
        notes.append("magnitude_unstable")
    if max_roundness > cfg.max_roundness:
        notes.append("elongated_or_artifact")
    if compact_spikes >= max(2, len(ordered) - 1):
        notes.append("radiation_spike_like")
    if median_noise_ratio > cfg.high_noise_ratio * 0.75:
        notes.append("background_radiation_hotspot")
    if speed >= cfg.spacecraft_speed_px_hr and track_span >= cfg.spacecraft_span_px and max_roundness > cfg.max_roundness * 0.6:
        notes.append("spacecraft_or_satellite_fast_mover")
    if track_span >= cfg.spacecraft_span_px and max_roundness > cfg.max_roundness * 0.75 and speed > cfg.spacecraft_speed_px_hr * 0.5:
        notes.append("spacecraft_or_satellite_streak")
    if any(d.saturated for d in ordered):
        notes.append("saturated")
    if any(d.stationary for d in ordered):
        notes.append("stationary_match")

    reportable = not notes
    return Tracklet(
        detections=list(ordered),
        score=score,
        fit_rms_px=fit_rms,
        speed_px_hr=speed,
        mean_snr=mean_snr,
        min_snr=min_snr,
        mag_span=mag_span,
        track_span_px=track_span,
        motion_angle_deg=motion_angle,
        median_radius_px=median_radius,
        median_positive_pixels=median_positive_pixels,
        reportable=reportable,
        notes=notes,
    )


def link_tracklets(detections_by_frame: List[List[Detection]], times: Sequence[dt.datetime], cfg: Config) -> List[Tracklet]:
    moving_by_frame = [
        [
            d
            for d in dets
            if not d.stationary
            and not d.saturated
            and cfg.min_radius_px <= d.radius <= cfg.max_radius_px
            and d.roundness <= cfg.max_roundness
            and passes_detection_quality(d, cfg)
        ]
        for dets in detections_by_frame
    ]
    indexes = [SpatialIndex(dets, max(cfg.link_radius_px, 8.0)) for dets in moving_by_frame]
    raw: List[Tracklet] = []
    n = len(moving_by_frame)

    for f0 in range(n - 1):
        for f1 in range(f0 + 1, n):
            dt01 = (times[f1] - times[f0]).total_seconds() / 3600.0
            if dt01 <= 0:
                continue
            for d0 in moving_by_frame[f0]:
                max_dist = cfg.max_speed_px_hr * dt01
                min_dist = cfg.min_speed_px_hr * dt01
                for d1 in indexes[f1].query(d0.rx, d0.ry, max_dist):
                    dist = math.hypot(d1.rx - d0.rx, d1.ry - d0.ry)
                    if dist < min_dist or dist > max_dist:
                        continue
                    vx = (d1.rx - d0.rx) / dt01
                    vy = (d1.ry - d0.ry) / dt01
                    chosen: Dict[int, Detection] = {f0: d0, f1: d1}
                    for f in range(n):
                        if f in chosen:
                            continue
                        dtf = (times[f] - times[f0]).total_seconds() / 3600.0
                        px = d0.rx + vx * dtf
                        py = d0.ry + vy * dtf
                        hit = indexes[f].nearest(px, py, cfg.link_radius_px)
                        if hit is not None:
                            chosen[f] = hit
                    if len(chosen) >= cfg.min_observations:
                        track = fit_track(list(chosen.values()), times, cfg)
                        raw.append(track)

    raw.sort(key=lambda t: t.score, reverse=True)
    accepted: List[Tracklet] = []
    used_ids: set[int] = set()
    for track in raw:
        ids = {d.id for d in track.detections}
        if len(ids & used_ids) >= 2:
            continue
        if any(similar_tracks(track, other) for other in accepted):
            continue
        accepted.append(track)
        used_ids.update(ids)
    return accepted


def angle_delta_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def circular_mean_deg(angles: Sequence[float], weights: Sequence[float]) -> float:
    sx = 0.0
    sy = 0.0
    for angle, weight in zip(angles, weights):
        rad = math.radians(angle)
        sx += math.cos(rad) * weight
        sy += math.sin(rad) * weight
    return (math.degrees(math.atan2(sy, sx)) + 360.0) % 360.0


def is_reliable_large_motion_track(track: Tracklet, cfg: Config) -> bool:
    """Keep bright, well-supported fast movers from being mistaken for noise."""
    if len(track.detections) < cfg.min_observations:
        return False
    if track.track_span_px < cfg.large_motion_span_px:
        return False
    if track.speed_px_hr < cfg.large_motion_min_speed_px_hr:
        return False
    if track.fit_rms_px > cfg.large_motion_max_fit_rms_px:
        return False
    if track.min_snr < cfg.large_motion_min_snr:
        return False
    if track.median_radius_px < cfg.large_motion_min_radius_px:
        return False
    if track.median_positive_pixels < cfg.large_motion_min_positive_pixels:
        return False
    if track.mag_span > cfg.max_mag_span:
        return False
    blocked_notes = {
        "too_few_points",
        "not_straight",
        "too_slow",
        "too_fast",
        "motion_span_too_small",
        "too_compact_for_reliable_psf",
        "magnitude_unstable",
        "elongated_or_artifact",
        "radiation_spike_like",
        "background_radiation_hotspot",
        "spacecraft_or_satellite_fast_mover",
        "spacecraft_or_satellite_streak",
        "saturated",
        "stationary_match",
    }
    return not any(note in blocked_notes for note in track.notes)


def is_large_motion_seed_detection(det: Detection, cfg: Config, threshold: float) -> bool:
    if det.snr < threshold:
        return False
    if det.radius < cfg.large_motion_min_radius_px:
        return False
    if det.positive_pixels < cfg.large_motion_min_positive_pixels:
        return False
    if det.local_noise_ratio > cfg.high_noise_ratio:
        return False
    compact = det.radius <= cfg.radiation_spike_radius_px
    if compact and (det.core_fraction >= cfg.max_core_fraction or det.sharpness >= cfg.max_spike_sharpness):
        return False
    return True


def local_mask_fraction(mask: np.ndarray, x: float, y: float, radius: int) -> float:
    cx = int(round(x))
    cy = int(round(y))
    r = max(0, int(radius))
    y0 = max(0, cy - r)
    y1 = min(mask.shape[0], cy + r + 1)
    x0 = max(0, cx - r)
    x1 = min(mask.shape[1], cx + r + 1)
    if y0 >= y1 or x0 >= x1:
        return 1.0
    return float(mask[y0:y1, x0:x1].mean())


def recovery_tracks_conflict(a: Tracklet, b: Tracklet, cfg: Config) -> bool:
    common_frames = sorted(set(a.frames) & set(b.frames))
    if len(common_frames) < 2:
        return False
    distances: List[float] = []
    for frame in common_frames:
        da = next(d for d in a.detections if d.frame == frame)
        db = next(d for d in b.detections if d.frame == frame)
        distances.append(math.hypot(da.rx - db.rx, da.ry - db.ry))
    mean_distance = sum(distances) / len(distances)
    if mean_distance <= cfg.large_motion_recovery_merge_px:
        return True
    if max(distances[0], distances[-1]) <= cfg.large_motion_recovery_merge_px * 1.5:
        return angle_delta_deg(a.motion_angle_deg, b.motion_angle_deg) <= 20.0
    return False


def recover_large_motion_tracklets(
    images: Sequence[FitsImage],
    aligned: Sequence[np.ndarray],
    median_image: np.ndarray,
    artifact_mask: np.ndarray,
    existing: Sequence[Tracklet],
    cfg: Config,
) -> Tuple[List[Tracklet], Optional[float], List[int], List[int]]:
    """Run a stricter low-threshold pass for large, fast, well-supported movers."""
    if not cfg.large_motion_recovery:
        return [], None, [], []
    if cfg.large_motion_recovery_threshold >= cfg.source_threshold:
        return [], None, [], []

    recovery_cfg = replace(
        cfg,
        source_threshold=cfg.large_motion_recovery_threshold,
        residual_source_limit=cfg.large_motion_recovery_source_limit,
        link_radius_px=max(cfg.link_radius_px, cfg.large_motion_recovery_link_radius_px),
        max_sources_per_frame=min(cfg.max_sources_per_frame, cfg.large_motion_recovery_source_limit * 4),
    )
    detections_by_frame, effective_threshold = detect_residual_sources(
        images,
        aligned,
        median_image,
        artifact_mask,
        recovery_cfg,
    )

    id_offset = 2_000_000
    raw_counts: List[int] = []
    filtered_counts: List[int] = []
    seed_frames: List[List[Detection]] = []
    for detections in detections_by_frame:
        raw_counts.append(len(detections))
        seeds: List[Detection] = []
        for det in detections:
            det.id += id_offset
            if not is_large_motion_seed_detection(det, cfg, effective_threshold):
                continue
            artifact_fraction = local_mask_fraction(
                artifact_mask,
                det.rx,
                det.ry,
                cfg.large_motion_recovery_context_px,
            )
            if artifact_fraction > cfg.large_motion_recovery_max_artifact_fraction:
                continue
            seeds.append(det)
        filtered_counts.append(len(seeds))
        seed_frames.append(seeds)

    if sum(filtered_counts) < cfg.min_observations:
        return [], effective_threshold, raw_counts, filtered_counts

    recovered_raw = link_tracklets(seed_frames, [img.time for img in images], recovery_cfg)
    recovered_raw.sort(key=lambda t: t.score, reverse=True)
    accepted: List[Tracklet] = []
    used_recovery_ids: set[int] = set()
    for track in recovered_raw:
        if not is_reliable_large_motion_track(track, cfg):
            continue
        ids = {det.id for det in track.detections}
        if ids & used_recovery_ids:
            continue
        if any(similar_tracks(track, other) for other in existing):
            continue
        if any(similar_tracks(track, other) for other in accepted):
            continue
        if any(recovery_tracks_conflict(track, other, cfg) for other in accepted):
            continue
        track.notes.append("large_motion_recovered")
        track.score += 15.0
        accepted.append(track)
        used_recovery_ids.update(ids)
        if len(accepted) >= cfg.large_motion_recovery_max_additions:
            break
    return accepted, effective_threshold, raw_counts, filtered_counts


def apply_motion_direction_consensus(tracklets: Sequence[Tracklet], cfg: Config) -> Optional[Tuple[float, int, float]]:
    """Reject direction outliers only when a strong image-set motion direction exists."""
    if not cfg.direction_consensus:
        return None
    candidates = [
        t
        for t in tracklets
        if t.reportable
        and not t.is_known
        and t.track_span_px >= cfg.direction_min_span_px
        and math.isfinite(t.motion_angle_deg)
    ]
    if len(candidates) < cfg.direction_min_tracks:
        return None

    weights = [max(1.0, min(t.track_span_px, 15.0)) / max(1.0, 1.0 + 0.25 * t.fit_rms_px) for t in candidates]
    total_weight = sum(weights)
    best_cluster: List[Tuple[Tracklet, float]] = []
    best_weight = 0.0
    for center in candidates:
        cluster = [
            (track, weight)
            for track, weight in zip(candidates, weights)
            if angle_delta_deg(track.motion_angle_deg, center.motion_angle_deg) <= cfg.direction_tolerance_deg
        ]
        cluster_weight = sum(weight for _, weight in cluster)
        if cluster_weight > best_weight:
            best_weight = cluster_weight
            best_cluster = cluster

    if len(best_cluster) < cfg.direction_min_tracks:
        return None
    fraction = best_weight / max(total_weight, 1e-9)
    if fraction < cfg.direction_cluster_fraction:
        return None

    consensus_angle = circular_mean_deg([track.motion_angle_deg for track, _ in best_cluster], [weight for _, weight in best_cluster])
    for track in candidates:
        delta = angle_delta_deg(track.motion_angle_deg, consensus_angle)
        if delta > cfg.direction_tolerance_deg:
            if is_reliable_large_motion_track(track, cfg):
                track.notes.append(f"large_motion_direction_exception:{delta:.1f}deg")
                track.score += 20.0
            else:
                track.notes.append(f"direction_outlier:{delta:.1f}deg")
                track.reportable = False
                track.score -= 35.0 + 0.4 * delta
        else:
            track.notes.append(f"direction_consistent:{delta:.1f}deg")
            track.score += 10.0 * (1.0 - delta / max(cfg.direction_tolerance_deg, 1e-6))
    return consensus_angle, len(best_cluster), fraction


def similar_tracks(a: Tracklet, b: Tracklet) -> bool:
    common_frames = sorted(set(a.frames) & set(b.frames))
    if len(common_frames) < 2:
        return False
    total = 0.0
    count = 0
    for frame in common_frames:
        da = next(d for d in a.detections if d.frame == frame)
        db = next(d for d in b.detections if d.frame == frame)
        total += math.hypot(da.rx - db.rx, da.ry - db.ry)
        count += 1
    return (total / max(count, 1)) < 5.0


def infer_obs_code(images: Sequence[FitsImage], override: str) -> str:
    if override and override.lower() != "auto":
        return override
    for image in images:
        if "OBSCODE" in image.header:
            return str(image.header["OBSCODE"]).strip()
    text = " ".join(str(img.header.get(k, "")) for img in images for k in ["TELESCOP", "ORIGIN", "INSTRUME"])
    upper = text.upper()
    if "PS2" in upper or "PAN-STARRS 2" in upper:
        return "F52"
    if "PS1" in upper or "PAN-STARRS 1" in upper or "GPC1" in upper:
        return "F51"
    return "F51"


def skybot_known_objects(images: Sequence[FitsImage], obs_code: str, cfg: Config) -> Tuple[List[KnownObject], Optional[str]]:
    if cfg.known_mode == "off":
        return [], None
    ref = images[0]
    ra_c, dec_c = ref.wcs.pixel_to_world(ref.width / 2.0, ref.height / 2.0)
    corners = [
        ref.wcs.pixel_to_world(0, 0),
        ref.wcs.pixel_to_world(ref.width - 1, 0),
        ref.wcs.pixel_to_world(0, ref.height - 1),
        ref.wcs.pixel_to_world(ref.width - 1, ref.height - 1),
    ]
    radius = max(angular_sep_arcsec(ra_c, dec_c, ra, dec) for ra, dec in corners) / 3600.0
    params = {
        "TIME": ref.time.strftime("%Y-%m-%dT%H:%M:%S"),
        "RA": f"{ra_c:.8f}",
        "DEC": f"{dec_c:.8f}",
        "SR": f"{min(radius * 1.2, 5.0):.5f}",
        "VERB": "3",
        "RESPONSEFORMAT": "json",
        "-observer": obs_code,
        "-filter": "120",
        "-objFilter": "100",
        "-from": "IASC_Auto_Finder",
    }
    url = SKYBOT_URL + "?" + urlencode(params)
    try:
        try:
            with urlopen(url, timeout=cfg.skybot_timeout_s) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except Exception as first_exc:
            if "CERTIFICATE_VERIFY_FAILED" not in str(first_exc):
                raise
            context = ssl._create_unverified_context()
            with urlopen(url, timeout=cfg.skybot_timeout_s, context=context) as response:
                raw = response.read().decode("utf-8", errors="replace")
        payload = json.loads(raw)
        objects: List[KnownObject] = []
        if isinstance(payload, dict):
            rows = payload.get("data") or payload.get("result") or payload.get("objects") or []
        else:
            rows = payload
        if isinstance(rows, str):
            rows = json.loads(rows)
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            name = str(row.get("Name") or row.get("name") or row.get("Object name") or "").strip()
            ra_val = row.get("_raj2000") or row.get("RA") or row.get("RA (deg)") or row.get("RA (hour)")
            dec_val = row.get("_decj2000") or row.get("DEC") or row.get("DEC (deg)")
            if not name or ra_val is None or dec_val is None:
                continue
            ra_deg = parse_ra_value(ra_val)
            dec_deg = parse_dec_value(dec_val)
            if ra_deg is None or dec_deg is None:
                continue
            vmag = row.get("VMag (mag)") or row.get("V") or row.get("mag")
            try:
                vmag_f = float(vmag) if vmag is not None else None
            except Exception:
                vmag_f = None
            objects.append(KnownObject(name=name, ra_deg=ra_deg, dec_deg=dec_deg, vmag=vmag_f))
        return objects, None
    except Exception as exc:
        if cfg.known_mode == "on":
            return [], f"SkyBoT lookup failed: {exc}"
        return [], f"SkyBoT lookup skipped or failed: {exc}"


def parse_ra_value(value: object) -> Optional[float]:
    if isinstance(value, (int, float)):
        val = float(value)
        return val * 15.0 if val <= 24.0 else val
    text = str(value).strip().replace(":", " ")
    parts = [p for p in text.split() if p]
    try:
        if len(parts) >= 3:
            h = float(parts[0])
            m = float(parts[1])
            s = float(parts[2])
            return (h + m / 60.0 + s / 3600.0) * 15.0
        val = float(text)
        return val * 15.0 if val <= 24.0 else val
    except Exception:
        return None


def parse_dec_value(value: object) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(":", " ")
    sign = -1.0 if text.startswith("-") else 1.0
    text = text.lstrip("+-")
    parts = [p for p in text.split() if p]
    try:
        if len(parts) >= 3:
            d = abs(float(parts[0]))
            m = float(parts[1])
            s = float(parts[2])
            return sign * (d + m / 60.0 + s / 3600.0)
        return sign * float(text)
    except Exception:
        return None


def mark_known_tracklets(tracklets: Sequence[Tracklet], known: Sequence[KnownObject], cfg: Config) -> None:
    if not known:
        return
    for track in tracklets:
        first = track.detections[0]
        best_name = None
        best_sep = cfg.known_match_arcsec
        for obj in known:
            sep = angular_sep_arcsec(first.ra, first.dec, obj.ra_deg, obj.dec_deg)
            if sep < best_sep:
                best_sep = sep
                best_name = obj.name
        if best_name:
            track.known_name = best_name
            track.reportable = False
            track.notes.append(f"known:{best_name}")


def angular_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1 = math.radians(ra1)
    d1 = math.radians(dec1)
    r2 = math.radians(ra2)
    d2 = math.radians(dec2)
    sd = math.sin((d2 - d1) / 2.0)
    sr = math.sin((r2 - r1) / 2.0)
    a = sd * sd + math.cos(d1) * math.cos(d2) * sr * sr
    return math.degrees(2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))) * 3600.0


def assign_designations(tracklets: Sequence[Tracklet], prefix: str, start_counter: int = 1) -> int:
    prefix = prefix.upper()
    counter = start_counter
    for track in tracklets:
        if track.reportable and not track.is_known:
            track.designation = f"{prefix}{counter:04d}"
            counter += 1
    return counter


def calibrated_or_relative_mag(det: Detection, image: FitsImage) -> Tuple[Optional[float], str]:
    for key in ("MAGZERO", "PHOTZP", "ZPT", "MAGZP", "ZEROPOINT"):
        if key in image.header:
            try:
                zp = float(image.header[key])
                return zp - 2.5 * math.log10(max(det.flux, 1e-6)), key
            except Exception:
                pass
    # Keep a bounded relative estimate for report readability, but mark it in CSV.
    rel = 21.0 + 0.15 * (det.mag_inst - (-13.0))
    return float(max(12.0, min(24.9, rel))), "relative"


def format_mpc_line(designation: str, when: dt.datetime, ra_deg: float, dec_deg: float, mag: Optional[float], band: str, obs_code: str) -> str:
    when = when.astimezone(UTC)
    day_fraction = (
        when.day
        + (when.hour * 3600.0 + when.minute * 60.0 + when.second + when.microsecond / 1e6)
        / 86400.0
    )
    date_str = f"C{when.year:04d} {when.month:02d} {day_fraction:09.6f}"

    ra_hours = (ra_deg % 360.0) / 15.0
    rah = int(ra_hours)
    ram_float = (ra_hours - rah) * 60.0
    ram = int(ram_float)
    ras = (ram_float - ram) * 60.0
    ra_str = f"{rah:02d} {ram:02d} {ras:06.3f}"

    sign = "+" if dec_deg >= 0 else "-"
    abs_dec = abs(dec_deg)
    decd = int(abs_dec)
    decm_float = (abs_dec - decd) * 60.0
    decm = int(decm_float)
    decs = (decm_float - decm) * 60.0
    dec_str = f"{sign}{decd:02d} {decm:02d} {decs:05.2f}"

    mag_str = "    " if mag is None else f"{mag:4.1f}"
    line = f"     {designation:<7s}  {date_str}{ra_str}{dec_str}         {mag_str} {band:<1s}      {obs_code}"
    return line.ljust(80)[:80]


def mpc_header_lines(obs_code: str, cfg: Config) -> List[str]:
    current_time = dt.datetime.now().strftime("%Y.%m.%d %H:%M:%S")
    return [
        f"COD {obs_code}",
        f"OBS {cfg.observer_names}",
        f"MEA {cfg.measurer_names}",
        f"TEL {cfg.tel_line}",
        f"ACK MPCReport file updated {current_time}",
        f"NET {cfg.net_line}",
    ]


def mpc_lines_for_track(track: Tracklet, images: Sequence[FitsImage], obs_code: str) -> List[str]:
    lines: List[str] = []
    if not track.designation:
        return lines
    for det in sorted(track.detections, key=lambda d: d.frame):
        image = images[det.frame]
        mag, _ = calibrated_or_relative_mag(det, image)
        lines.append(format_mpc_line(track.designation, image.time, det.ra, det.dec, mag, "G", obs_code))
    return lines


def write_mpc_report(dataset_name: str, images: Sequence[FitsImage], tracklets: Sequence[Tracklet], obs_code: str, out_dir: Path, cfg: Config) -> Path:
    path = out_dir / f"{dataset_name}_MPC_report.txt"
    reportable = [t for t in tracklets if t.reportable and not t.is_known and t.designation]
    lines = mpc_header_lines(obs_code, cfg)
    if not reportable:
        lines.append("No moving objects detected")
    else:
        for track in reportable[: cfg.max_report_objects]:
            lines.extend(mpc_lines_for_track(track, images, obs_code))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_candidates_csv(dataset_name: str, images: Sequence[FitsImage], tracklets: Sequence[Tracklet], out_dir: Path) -> Path:
    path = out_dir / f"{dataset_name}_candidates.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "designation",
                "status",
                "known_name",
                "score",
                "fit_rms_px",
                "speed_px_hr",
                "mean_snr",
                "min_snr",
                "track_span_px",
                "motion_angle_deg",
                "mag_span",
                "median_radius_px",
                "median_positive_pixels",
                "notes",
                "frame",
                "fits_file",
                "utc_mid_exposure",
                "x",
                "y",
                "ref_x",
                "ref_y",
                "ra_deg",
                "dec_deg",
                "snr",
                "radius_px",
                "roundness",
                "core_fraction",
                "positive_pixels",
                "sharpness",
                "local_noise_ratio",
                "mag",
                "mag_source",
            ]
        )
        for track in tracklets:
            status = "known" if track.is_known else ("reportable_unknown" if track.reportable else "rejected")
            for det in track.detections:
                mag, mag_source = calibrated_or_relative_mag(det, images[det.frame])
                writer.writerow(
                    [
                        track.designation,
                        status,
                        track.known_name or "",
                        f"{track.score:.3f}",
                        f"{track.fit_rms_px:.3f}",
                        f"{track.speed_px_hr:.3f}",
                        f"{track.mean_snr:.3f}",
                        f"{track.min_snr:.3f}",
                        f"{track.track_span_px:.3f}",
                        f"{track.motion_angle_deg:.2f}",
                        f"{track.mag_span:.3f}",
                        f"{track.median_radius_px:.3f}",
                        f"{track.median_positive_pixels:.1f}",
                        ";".join(track.notes),
                        det.frame + 1,
                        images[det.frame].path.name,
                        images[det.frame].time.isoformat(),
                        f"{det.x:.3f}",
                        f"{det.y:.3f}",
                        f"{det.rx:.3f}",
                        f"{det.ry:.3f}",
                        f"{det.ra:.8f}",
                        f"{det.dec:.8f}",
                        f"{det.snr:.2f}",
                        f"{det.radius:.3f}",
                        f"{det.roundness:.3f}",
                        f"{det.core_fraction:.3f}",
                        det.positive_pixels,
                        f"{det.sharpness:.2f}",
                        f"{det.local_noise_ratio:.2f}",
                        "" if mag is None else f"{mag:.2f}",
                        mag_source,
                    ]
                )
    return path


def render_uint8(data: np.ndarray, size_limit: Optional[int] = None) -> Image.Image:
    if Image is None:
        raise RuntimeError("Pillow is required for image output")
    sample = data[::4, ::4].astype(np.float64, copy=False)
    lo, hi = np.percentile(sample[np.isfinite(sample)], [1.0, 99.7])
    if hi <= lo:
        lo, hi = float(np.min(sample)), float(np.max(sample))
    scaled = np.clip((data - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    arr = (scaled * 255.0).astype(np.uint8)
    img = Image.fromarray(arr, mode="L").convert("RGB")
    if size_limit:
        scale = min(1.0, float(size_limit) / max(img.size))
        if scale < 1.0:
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.BILINEAR)
    return img


def draw_label(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str, fill: Tuple[int, int, int]) -> None:
    x, y = xy
    draw.rectangle([x - 2, y - 2, x + 8 * len(text) + 4, y + 14], fill=(0, 0, 0))
    draw.text((x, y), text, fill=fill)


def create_whole_blink(images: Sequence[FitsImage], out_path: Path, cfg: Config) -> Optional[Path]:
    if Image is None:
        return None
    frames: List[Image.Image] = []
    ref = images[0]
    ref_ra, ref_dec = ref.wcs.pixel_to_world(ref.width / 2.0, ref.height / 2.0)
    ref_x, ref_y = ref.width / 2.0, ref.height / 2.0
    for image in images:
        img = render_uint8(image.data, size_limit=cfg.blink_size)
        scale = img.width / image.width
        in_x, in_y = image.wcs.world_to_pixel(ref_ra, ref_dec)
        dx = (in_x - ref_x) * scale
        dy = (in_y - ref_y) * scale
        # PIL affine transform maps output pixels to input pixels.
        aligned = img.transform(img.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy), resample=Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(aligned)
        draw_label(draw, (8, 8), image.time.strftime("T%H:%M:%S"), (255, 230, 80))
        frames.append(aligned)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=450, loop=0)
    return out_path


def crop_same_sky(image: FitsImage, center_ra: float, center_dec: float, half: int) -> Tuple[Image.Image, Tuple[float, float]]:
    if Image is None:
        raise RuntimeError("Pillow is required for image output")
    cx, cy = image.wcs.world_to_pixel(center_ra, center_dec)
    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    x1 = x0 + 2 * half
    y1 = y0 + 2 * half
    padded = np.pad(image.data, ((half, half), (half, half)), mode="edge")
    crop = padded[y0 + half : y1 + half, x0 + half : x1 + half]
    return render_uint8(crop), (cx - x0, cy - y0)


def create_tracklet_images(dataset_name: str, images: Sequence[FitsImage], track: Tracklet, out_dir: Path, cfg: Config, obs_code: str) -> Dict[str, str]:
    if Image is None:
        return {}
    if not track.designation and not track.known_name:
        safe_name = f"candidate_{abs(hash(tuple(d.id for d in track.detections))) % 100000:05d}"
    else:
        safe_name = track.designation or clean_name(track.known_name or "known")
    half = cfg.cutout_half_size
    center_ra = float(np.mean([d.ra for d in track.detections]))
    center_dec = float(np.mean([d.dec for d in track.detections]))

    gif_frames: List[Image.Image] = []
    panel_frames: List[Image.Image] = []
    det_by_frame = {d.frame: d for d in track.detections}
    for idx, image in enumerate(images):
        crop, _ = crop_same_sky(image, center_ra, center_dec, half)
        draw = ImageDraw.Draw(crop)
        if idx in det_by_frame:
            det = det_by_frame[idx]
            tx, ty = image.wcs.world_to_pixel(det.ra, det.dec)
            cx, cy = image.wcs.world_to_pixel(center_ra, center_dec)
            px = int(round(half + (tx - cx)))
            py = int(round(half + (ty - cy)))
            draw.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(255, 40, 40), width=2)
        draw_label(draw, (4, 4), f"F{idx + 1}", (255, 230, 80))
        gif_frames.append(crop)
        panel_frames.append(crop.copy())

    gif_path = out_dir / f"{dataset_name}_{safe_name}_blink.gif"
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=450, loop=0)

    panel_w = panel_frames[0].width * len(panel_frames)
    panel_h = panel_frames[0].height + 28
    panel = Image.new("RGB", (panel_w, panel_h), (0, 0, 0))
    draw = ImageDraw.Draw(panel)
    title = safe_name
    if track.known_name:
        title += f" known={track.known_name}"
    draw.text((8, panel_h - 22), f"{title} score={track.score:.1f} rms={track.fit_rms_px:.2f}px", fill=(255, 255, 255))
    for i, frame in enumerate(panel_frames):
        panel.paste(frame, (i * frame.width, 0))
    png_path = out_dir / f"{dataset_name}_{safe_name}_cutouts.png"
    panel.save(png_path)
    orbit_path = create_orbit_plot(dataset_name, track, images, obs_code, out_dir / f"{dataset_name}_{safe_name}_orbit.png", cfg)
    return {"blink": str(gif_path), "cutout": str(png_path), "orbit": str(orbit_path)}


def draw_observed_motion_plot(dataset_name: str, track: Tracklet, out_path: Path, note: str = "") -> Path:
    if Image is None:
        return out_path
    width, height = 760, 520
    margin_left, margin_right = 80, 28
    margin_top, margin_bottom = 50, 72
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    ink = (30, 42, 68)
    grid = (218, 224, 232)
    accent = (29, 78, 216)
    ra_values = [d.ra for d in track.detections]
    dec_values = [d.dec for d in track.detections]
    if len(ra_values) == 1:
        ra_values = [ra_values[0] - 0.001, ra_values[0] + 0.001]
        dec_values = [dec_values[0] - 0.001, dec_values[0] + 0.001]
    ra_min, ra_max = min(ra_values), max(ra_values)
    dec_min, dec_max = min(dec_values), max(dec_values)
    ra_pad = max((ra_max - ra_min) * 0.25, 0.0005)
    dec_pad = max((dec_max - dec_min) * 0.25, 0.0005)
    ra_min -= ra_pad
    ra_max += ra_pad
    dec_min -= dec_pad
    dec_max += dec_pad

    plot_left = margin_left
    plot_right = width - margin_right
    plot_top = margin_top
    plot_bottom = height - margin_bottom

    draw.rectangle([plot_left, plot_top, plot_right, plot_bottom], outline=ink, width=2)
    for i in range(1, 5):
        x = plot_left + i * (plot_right - plot_left) / 5
        y = plot_top + i * (plot_bottom - plot_top) / 5
        draw.line([(x, plot_top), (x, plot_bottom)], fill=grid)
        draw.line([(plot_left, y), (plot_right, y)], fill=grid)

    def map_point(ra: float, dec: float) -> Tuple[float, float]:
        # RA is traditionally shown increasing to the left on sky plots.
        x = plot_left + (ra_max - ra) / max(ra_max - ra_min, 1e-9) * (plot_right - plot_left)
        y = plot_bottom - (dec - dec_min) / max(dec_max - dec_min, 1e-9) * (plot_bottom - plot_top)
        return x, y

    points = [map_point(d.ra, d.dec) for d in sorted(track.detections, key=lambda d: d.frame)]
    if len(points) >= 2:
        draw.line(points, fill=accent, width=3)
    for idx, (x, y) in enumerate(points, 1):
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(220, 38, 38), outline=(127, 29, 29), width=2)
        draw.text((x + 8, y - 8), f"T{idx}", fill=ink)

    title = f"{dataset_name} {track.designation} observed sky motion"
    draw.text((margin_left, 18), title, fill=ink)
    draw.text((margin_left, height - 42), "Right Ascension (J2000, degrees; reversed)", fill=ink)
    draw.text((8, margin_top + 8), "Declination", fill=ink)
    draw.text((plot_left, plot_bottom + 16), f"{ra_max:.6f}", fill=ink)
    draw.text((plot_right - 70, plot_bottom + 16), f"{ra_min:.6f}", fill=ink)
    draw.text((10, plot_top - 8), f"{dec_max:.6f}", fill=ink)
    draw.text((10, plot_bottom - 8), f"{dec_min:.6f}", fill=ink)
    if note:
        draw.text((margin_left, height - 20), note[:95], fill=(127, 29, 29))
    img.save(out_path)
    return out_path


def strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)


def find_orb_base_stem(out_path: Path) -> str:
    stem = out_path.stem
    return stem[:-6] if stem.endswith("_orbit") else stem


def encode_multipart_form(fields: Dict[str, str]) -> Tuple[bytes, str]:
    boundary = "----IASCFindOrb" + uuid.uuid4().hex
    chunks: List[bytes] = []
    for name, value in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def normalized_object_id(value: object) -> str:
    return str(value or "").replace(" ", "").strip().upper()


def find_matching_find_orb_object(data: Dict[str, object], designation: str, expected_obs: int) -> Optional[Dict[str, object]]:
    objects = data.get("objects")
    if not isinstance(objects, dict):
        return None
    wanted = normalized_object_id(designation)
    for key, obj in objects.items():
        if not isinstance(obj, dict):
            continue
        candidates = [key, obj.get("object"), obj.get("packed")]
        if any(normalized_object_id(candidate) == wanted for candidate in candidates):
            observations = obj.get("observations", {})
            if isinstance(observations, dict) and expected_obs:
                count = int(observations.get("count", 0) or 0)
                if count and count != expected_obs:
                    return None
            return obj
    return None


def resolve_find_orb_dir(cfg: Config) -> Optional[Path]:
    script_dir = Path(__file__).resolve().parent
    candidates: List[Path] = []
    if cfg.find_orb_dir:
        candidates.append(cfg.find_orb_dir)
    candidates.extend(
        [
            script_dir / "tools" / "find_orb64",
            cfg.root.parent / "tools" / "find_orb64",
            cfg.output_root.parent / "tools" / "find_orb64",
        ]
    )
    for candidate in candidates:
        if (candidate / "fo64.exe").exists() and (candidate / "efindorb.txt").exists():
            return candidate.resolve()
    return None


def project_pluto_web_result(
    designation: str,
    mpc_lines: Sequence[str],
    obs_code: str,
    out_path: Path,
    cfg: Config,
) -> Dict[str, object]:
    base_stem = find_orb_base_stem(out_path)
    fields = {
        "TextArea": "\n".join(mpc_lines) + "\n",
        "obj_name": designation,
        "year": "now",
        "n_steps": "20",
        "stepsize": "1",
        "mpc_code": obs_code,
        "faint_limit": "99",
        "ephem_type": "0",
        "sigmas": "on",
        "element_center": "-2",
        "epoch": "default",
        "resids": "0",
        "language": "e",
        "file_no": "1",
    }
    body, content_type = encode_multipart_form(fields)
    request = Request(
        cfg.find_orb_url,
        data=body,
        headers={
            "Content-Type": content_type,
            "User-Agent": "IASC-auto-finder/1.0",
            "Referer": FIND_ORB_PAGE_URL,
            "Accept": "application/json,text/plain,*/*",
        },
    )
    raw_path = out_path.with_name(f"{base_stem}_find_orb_web_response.txt")
    try:
        with urlopen(request, timeout=cfg.find_orb_timeout_s, context=ssl._create_unverified_context()) as response:
            payload = response.read()
            content_type_header = response.headers.get("content-type", "")
    except HTTPError as exc:
        payload = exc.read()
        raw_path.write_bytes(payload)
        return {"ok": False, "source": "Project Pluto online Find_Orb", "error": f"HTTP {exc.code} from online Find_Orb", "raw": str(raw_path)}
    except (URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "source": "Project Pluto online Find_Orb", "error": f"online Find_Orb request failed: {exc}"}

    if "json" in content_type_header.lower() or payload.lstrip().startswith(b"{"):
        raw_path = out_path.with_name(f"{base_stem}_find_orb_web_response.json")
    raw_path.write_bytes(payload)
    try:
        data = json.loads(payload.decode("utf-8", "replace"))
    except Exception as exc:
        return {"ok": False, "source": "Project Pluto online Find_Orb", "error": f"online Find_Orb returned non-JSON output: {exc}", "raw": str(raw_path)}
    obj = find_matching_find_orb_object(data, designation, len(mpc_lines))
    if not obj:
        ids = ", ".join(str(v) for v in data.get("ids", [])[:4]) if isinstance(data.get("ids"), list) else "unknown"
        return {"ok": False, "source": "Project Pluto online Find_Orb", "error": f"online Find_Orb response did not match {designation}; ids={ids}", "raw": str(raw_path)}
    return {"ok": True, "source": "Project Pluto online Find_Orb", "object": obj, "raw": str(raw_path)}


def project_pluto_local_result(
    designation: str,
    mpc_lines: Sequence[str],
    input_path: Path,
    out_path: Path,
    cfg: Config,
) -> Dict[str, object]:
    base_stem = find_orb_base_stem(out_path)
    fo_dir = resolve_find_orb_dir(cfg)
    if not fo_dir:
        return {"ok": False, "source": "Project Pluto local Find_Orb", "error": "fo64.exe installation was not found under tools/find_orb64"}

    for name in FIND_ORB_OUTPUT_FILES:
        try:
            (fo_dir / name).unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    log_path = out_path.with_name(f"{base_stem}_find_orb_log.txt")
    try:
        completed = subprocess.run(
            [str(fo_dir / "fo64.exe"), str(input_path), "-D", "environ.def"],
            cwd=str(fo_dir),
            input="\n",
            capture_output=True,
            text=True,
            timeout=max(30.0, cfg.find_orb_timeout_s),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "source": "Project Pluto local Find_Orb", "error": "local fo64.exe timed out"}
    except OSError as exc:
        return {"ok": False, "source": "Project Pluto local Find_Orb", "error": f"could not run local fo64.exe: {exc}"}

    log_path.write_text(strip_ansi((completed.stdout or "") + "\n" + (completed.stderr or "")), encoding="utf-8")
    copied: Dict[str, str] = {"log": str(log_path)}
    for name in FIND_ORB_OUTPUT_FILES:
        src = fo_dir / name
        if src.exists():
            dst = out_path.with_name(f"{base_stem}_find_orb_{name}")
            shutil.copy2(src, dst)
            copied[name] = str(dst)

    total_path = copied.get("total.json")
    if not total_path:
        return {"ok": False, "source": "Project Pluto local Find_Orb", "error": "local Find_Orb did not produce total.json", **copied}
    try:
        data = json.loads(Path(total_path).read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "source": "Project Pluto local Find_Orb", "error": f"could not parse total.json: {exc}", **copied}
    obj = find_matching_find_orb_object(data, designation, len(mpc_lines))
    if not obj:
        return {"ok": False, "source": "Project Pluto local Find_Orb", "error": f"local Find_Orb output did not include {designation}", **copied}
    return {"ok": True, "source": "Project Pluto local Find_Orb", "object": obj, **copied}


def orbital_xy(elements: Dict[str, object], true_anomaly_deg: float) -> Tuple[float, float]:
    a = float(elements["a"])
    e = float(elements["e"])
    inc = math.radians(float(elements.get("i", 0.0)))
    node = math.radians(float(elements.get("asc_node", 0.0)))
    arg_per = math.radians(float(elements.get("arg_per", 0.0)))
    f = math.radians(true_anomaly_deg)
    r = a * (1.0 - e * e) / max(1.0 + e * math.cos(f), 1e-9)
    u = arg_per + f
    x = r * (math.cos(node) * math.cos(u) - math.sin(node) * math.sin(u) * math.cos(inc))
    y = r * (math.sin(node) * math.cos(u) + math.cos(node) * math.sin(u) * math.cos(inc))
    return x, y


def true_anomaly_from_mean(elements: Dict[str, object]) -> Optional[float]:
    try:
        e = float(elements["e"])
        mean = math.radians(float(elements.get("M", 0.0)) % 360.0)
    except Exception:
        return None
    if not (0.0 <= e < 0.98):
        return None
    eccentric = mean if e < 0.8 else math.pi
    for _ in range(30):
        denom = max(1.0 - e * math.cos(eccentric), 1e-9)
        eccentric -= (eccentric - e * math.sin(eccentric) - mean) / denom
    true_anomaly = 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(eccentric / 2.0), math.sqrt(1.0 - e) * math.cos(eccentric / 2.0))
    return math.degrees(true_anomaly) % 360.0


def format_element_value(elements: Dict[str, object], key: str, suffix: str = "") -> str:
    try:
        value = float(elements[key])
    except Exception:
        return "n/a"
    if abs(value) >= 100:
        return f"{value:.1f}{suffix}"
    if abs(value) >= 10:
        return f"{value:.2f}{suffix}"
    return f"{value:.3f}{suffix}"


def draw_find_orb_orbit_plot(dataset_name: str, designation: str, result: Dict[str, object], out_path: Path) -> Path:
    if Image is None:
        return out_path
    obj = result.get("object")
    if not isinstance(obj, dict):
        return out_path
    elements = obj.get("elements")
    if not isinstance(elements, dict):
        return out_path

    try:
        e = float(elements["e"])
        a = float(elements["a"])
    except Exception:
        return out_path
    if not (math.isfinite(a) and math.isfinite(e) and a > 0 and 0 <= e < 1):
        return out_path

    points = [orbital_xy(elements, deg) for deg in np.linspace(0.0, 360.0, 361)]
    radii = [math.hypot(x, y) for x, y in points]
    limit = max(1.6, min(12.0, max(radii) * 1.08))

    width, height = 900, 620
    plot_left, plot_top = 46, 46
    plot_size = 530
    cx = plot_left + plot_size / 2
    cy = plot_top + plot_size / 2
    scale = (plot_size / 2 - 22) / limit
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    ink = (24, 35, 54)
    muted = (97, 112, 132)
    grid = (218, 224, 232)
    earth = (37, 99, 235)
    asteroid = (220, 38, 38)
    sun = (245, 158, 11)

    draw.rectangle([plot_left, plot_top, plot_left + plot_size, plot_top + plot_size], outline=(203, 213, 225), width=1)
    for r_au in [0.5, 1.0, 2.0, 5.0, 10.0]:
        if r_au <= limit:
            rr = r_au * scale
            draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=grid, width=1)
            draw.text((cx + rr + 4, cy - 10), f"{r_au:g} AU", fill=muted)
    draw.line([(plot_left + 12, cy), (plot_left + plot_size - 12, cy)], fill=grid)
    draw.line([(cx, plot_top + 12), (cx, plot_top + plot_size - 12)], fill=grid)

    earth_r = 1.0 * scale
    draw.ellipse([cx - earth_r, cy - earth_r, cx + earth_r, cy + earth_r], outline=earth, width=2)
    mapped = [(cx + x * scale, cy - y * scale) for x, y in points if math.hypot(x, y) <= limit]
    if len(mapped) > 1:
        draw.line(mapped, fill=asteroid, width=3)

    draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=sun, outline=(146, 64, 14), width=2)
    draw.text((cx + 10, cy + 8), "Sun", fill=ink)
    draw.text((cx + earth_r + 8, cy + 4), "Earth orbit", fill=earth)

    current_anomaly = true_anomaly_from_mean(elements)
    if current_anomaly is not None:
        x, y = orbital_xy(elements, current_anomaly)
        if math.hypot(x, y) <= limit:
            sx, sy = cx + x * scale, cy - y * scale
            draw.ellipse([sx - 7, sy - 7, sx + 7, sy + 7], fill=asteroid, outline=(127, 29, 29), width=2)
            draw.text((sx + 9, sy - 8), "epoch", fill=asteroid)

    text_x = plot_left + plot_size + 28
    draw.text((plot_left, 18), f"{dataset_name} {designation}", fill=ink)
    draw.text((text_x, 46), "Project Pluto Find_Orb", fill=ink)
    draw.text((text_x, 70), str(result.get("source", "Find_Orb")), fill=muted)
    lines = [
        f"a  {format_element_value(elements, 'a', ' AU')}",
        f"e  {format_element_value(elements, 'e')}",
        f"i  {format_element_value(elements, 'i', ' deg')}",
        f"q  {format_element_value(elements, 'q', ' AU')}",
        f"Q  {format_element_value(elements, 'Q', ' AU')}",
        f"H  {format_element_value(elements, 'H')}",
        f"RMS {format_element_value(elements, 'rms_residual', ' arcsec')}",
        f"U  {format_element_value(elements, 'U')}",
    ]
    moids = elements.get("MOIDs")
    if isinstance(moids, dict) and "Earth" in moids:
        lines.append(f"Earth MOID {float(moids['Earth']):.3f} AU")
    epoch = str(elements.get("epoch_iso", ""))
    if epoch:
        lines.append(f"Epoch {epoch[:10]}")
    observations = obj.get("observations")
    if isinstance(observations, dict):
        lines.append(f"Obs used {observations.get('used', '?')}/{observations.get('count', '?')}")

    y = 112
    for line in lines:
        draw.text((text_x, y), line, fill=ink)
        y += 24
    if limit >= 11.9:
        draw.text((plot_left, plot_top + plot_size + 14), "Outer part clipped at 12 AU for readability.", fill=muted)
    draw.text((text_x, height - 50), "Raw Find_Orb files are saved beside this image.", fill=muted)
    img.save(out_path)
    return out_path


def create_orbit_plot(dataset_name: str, track: Tracklet, images: Sequence[FitsImage], obs_code: str, out_path: Path, cfg: Config) -> Path:
    if Image is None:
        return out_path
    if cfg.orbit_backend == "none":
        return out_path
    designation = track.designation or clean_name(track.known_name or "candidate")
    mpc_lines = mpc_lines_for_track(track, images, obs_code)
    if not mpc_lines:
        return draw_observed_motion_plot(dataset_name, track, out_path, "Find_Orb skipped: no MPC lines")

    base_stem = find_orb_base_stem(out_path)
    input_path = out_path.with_name(f"{base_stem}_find_orb_input.txt")
    input_path.write_text("\n".join(mpc_lines) + "\n", encoding="utf-8")

    errors: List[str] = []
    result: Optional[Dict[str, object]] = None
    if cfg.orbit_backend in ("auto", "web"):
        web_result = project_pluto_web_result(designation, mpc_lines, obs_code, out_path, cfg)
        if web_result.get("ok"):
            result = web_result
        else:
            errors.append(str(web_result.get("error", "online Find_Orb failed")))

    if result is None and cfg.orbit_backend in ("auto", "local"):
        local_result = project_pluto_local_result(designation, mpc_lines, input_path, out_path, cfg)
        if local_result.get("ok"):
            result = local_result
        else:
            errors.append(str(local_result.get("error", "local Find_Orb failed")))

    status_path = out_path.with_name(f"{base_stem}_find_orb_status.txt")
    if result is not None:
        status_lines = [f"OK: {result.get('source', 'Find_Orb')}", f"Input: {input_path}"]
        for error in errors:
            status_lines.append(f"Fallback reason: {error}")
        for key in ["raw", "total.json", "elements.txt", "mpc_fmt.txt", "errors.txt", "log"]:
            if result.get(key):
                status_lines.append(f"{key}: {result[key]}")
        status_path.write_text("\n".join(status_lines) + "\n", encoding="utf-8")
        return draw_find_orb_orbit_plot(dataset_name, designation, result, out_path)

    note = "Find_Orb unavailable: " + "; ".join(errors[-2:])
    status_path.write_text(note + "\n", encoding="utf-8")
    if cfg.orbit_backend == "observed":
        note = "Observed sky motion only"
    return draw_observed_motion_plot(dataset_name, track, out_path, note[:120])


def create_dataset_marked_overview(dataset_name: str, images: Sequence[FitsImage], tracks: Sequence[Tracklet], out_dir: Path, cfg: Config) -> Optional[Path]:
    if Image is None or not tracks:
        return None
    ref = images[0]
    img = render_uint8(ref.data, size_limit=cfg.blink_size)
    scale = img.width / ref.width
    draw = ImageDraw.Draw(img)
    colors = [
        (255, 50, 50),
        (24, 140, 255),
        (255, 178, 0),
        (42, 190, 95),
        (180, 90, 255),
        (255, 90, 180),
    ]
    for idx, track in enumerate(tracks):
        color = colors[idx % len(colors)]
        points = []
        for det in sorted(track.detections, key=lambda d: d.frame):
            x, y = ref.wcs.world_to_pixel(det.ra, det.dec)
            if 0 <= x < ref.width and 0 <= y < ref.height:
                points.append((int(round(x * scale)), int(round(y * scale))))
        if not points:
            continue
        if len(points) >= 2:
            draw.line(points, fill=color, width=2)
        for x, y in points:
            draw.ellipse([x - 8, y - 8, x + 8, y + 8], outline=color, width=3)
        label_x, label_y = points[0]
        draw_label(draw, (label_x + 10, max(4, label_y - 16)), track.designation, color)
    path = out_dir / f"{dataset_name}_marked_targets.png"
    img.save(path)
    return path


def create_known_overlay(dataset_name: str, images: Sequence[FitsImage], known: Sequence[KnownObject], out_dir: Path, cfg: Config) -> Optional[Path]:
    if Image is None or not known:
        return None
    ref = images[0]
    img = render_uint8(ref.data, size_limit=cfg.blink_size)
    scale = img.width / ref.width
    draw = ImageDraw.Draw(img)
    for obj in known:
        x, y = ref.wcs.world_to_pixel(obj.ra_deg, obj.dec_deg)
        if 0 <= x < ref.width and 0 <= y < ref.height:
            sx = int(round(x * scale))
            sy = int(round(y * scale))
            draw.rectangle([sx - 6, sy - 6, sx + 6, sy + 6], outline=(255, 40, 40), width=2)
            label = obj.name[:18]
            draw.text((sx + 8, sy - 6), label, fill=(255, 80, 80))
    path = out_dir / f"{dataset_name}_known_overlay.png"
    img.save(path)
    return path


def clean_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)[:40]


def process_dataset(dataset_dir: Path, cfg: Config, designation_start: int = 1) -> Dict[str, object]:
    dataset_name = dataset_dir.name
    out_dir = cfg.output_root / dataset_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fits_files = sorted_fits_files(dataset_dir)
    if len(fits_files) < cfg.min_observations:
        return {"dataset": dataset_name, "error": "fewer than 3 FITS images"}

    print(f"\n[{dataset_name}] loading {len(fits_files)} FITS images")
    images = [read_fits(path) for path in fits_files]
    ref_wcs = images[0].wcs
    obs_code = infer_obs_code(images, cfg.obs_code)

    aligned, shifts = align_images_to_reference(images)
    median_image = np.median(np.stack(aligned), axis=0).astype(np.float32)
    artifact_mask = build_artifact_mask(images, aligned, median_image, cfg)
    print(f"  WCS shifts: {[tuple(round(v, 2) for v in s) for s in shifts]}")
    print(f"  artifact mask: {artifact_mask.mean() * 100.0:.1f}% of pixels")

    detections_by_frame, effective_threshold = detect_residual_sources(images, aligned, median_image, artifact_mask, cfg)
    if effective_threshold != cfg.source_threshold:
        print(f"  residual threshold raised to {effective_threshold:.2f}")
    for idx, detections in enumerate(detections_by_frame):
        print(f"  frame {idx + 1}: {len(detections)} residual sources")
    moving_counts = [len(dets) for dets in detections_by_frame]

    tracklets = link_tracklets(detections_by_frame, [img.time for img in images], cfg)
    force_missing_measurements(tracklets, images, aligned, median_image, artifact_mask, cfg)
    recovered, recovery_threshold, recovery_raw_counts, recovery_seed_counts = recover_large_motion_tracklets(
        images,
        aligned,
        median_image,
        artifact_mask,
        tracklets,
        cfg,
    )
    if recovered:
        tracklets.extend(recovered)
        raw_text = ",".join(str(v) for v in recovery_raw_counts)
        seed_text = ",".join(str(v) for v in recovery_seed_counts)
        threshold_text = f"{recovery_threshold:.2f}" if recovery_threshold is not None else "n/a"
        print(
            f"  large-motion recovery: added {len(recovered)} tracklets "
            f"(threshold {threshold_text}, seeds {seed_text}, raw {raw_text})"
        )
    tracklets.sort(key=lambda t: t.score, reverse=True)
    print(f"  linked tracklets: {len(tracklets)}")

    known, known_error = skybot_known_objects(images, obs_code, cfg)
    if known_error:
        (out_dir / f"{dataset_name}_known_lookup.txt").write_text(known_error + "\n", encoding="utf-8")
        print(f"  known lookup: {known_error}")
    else:
        print(f"  known lookup: {len(known)} objects")
    mark_known_tracklets(tracklets, known, cfg)
    direction_info = apply_motion_direction_consensus(tracklets, cfg)
    if direction_info:
        angle, count, fraction = direction_info
        print(f"  motion direction consensus: {angle:.1f} deg ({count} tracks, {fraction:.0%} weighted)")
        tracklets.sort(key=lambda t: t.score, reverse=True)
    next_designation = assign_designations(tracklets, cfg.prefix, designation_start)

    # Write products.
    reportable = [t for t in tracklets if t.reportable and not t.is_known]
    mpc_path = write_mpc_report(dataset_name, images, tracklets, obs_code, out_dir, cfg)
    csv_path = write_candidates_csv(dataset_name, images, tracklets, out_dir)
    blink_path = create_whole_blink(images, out_dir / f"{dataset_name}_blink.gif", cfg)
    overlay_path = create_known_overlay(dataset_name, images, known, out_dir, cfg)
    overview_path = create_dataset_marked_overview(dataset_name, images, reportable, out_dir, cfg)
    image_products: List[str] = []
    target_assets: Dict[str, Dict[str, str]] = {}
    for track in tracklets:
        if track.reportable or track.is_known:
            assets = create_tracklet_images(dataset_name, images, track, out_dir, cfg, obs_code)
            image_products.extend([v for v in assets.values() if v])
            if track.designation:
                target_assets[track.designation] = assets

    rejected = [t for t in tracklets if not t.reportable and not t.is_known]
    known_tracks = [t for t in tracklets if t.is_known]
    submission_targets = []
    for track in reportable:
        submission_targets.append(
            {
                "designation": track.designation,
                "mpc_lines": mpc_lines_for_track(track, images, obs_code),
                "orbit": target_assets.get(track.designation, {}).get("orbit", ""),
                "cutout": target_assets.get(track.designation, {}).get("cutout", ""),
            }
        )
    print(f"  reportable unknown: {len(reportable)}, known: {len(known_tracks)}, rejected: {len(rejected)}")
    return {
        "dataset": dataset_name,
        "fits": len(fits_files),
        "obs_code": obs_code,
        "sources": sum(len(d) for d in detections_by_frame),
        "moving_sources": sum(moving_counts),
        "threshold": f"{effective_threshold:.2f}",
        "tracklets": len(tracklets),
        "reportable_unknown": len(reportable),
        "known": len(known_tracks),
        "rejected": len(rejected),
        "first_designation": reportable[0].designation if reportable else "",
        "last_designation": reportable[-1].designation if reportable else "",
        "next_designation": next_designation,
        "mpc_report": str(mpc_path),
        "candidates_csv": str(csv_path),
        "blink": str(blink_path) if blink_path else "",
        "known_overlay": str(overlay_path) if overlay_path else "",
        "marked_overview": str(overview_path) if overview_path else "",
        "products": len(image_products),
        "error": "",
        "_submission": {
            "dataset": dataset_name,
            "obs_code": obs_code,
            "header_lines": mpc_header_lines(obs_code, cfg),
            "targets": submission_targets,
            "marked_overview": str(overview_path) if overview_path else "",
        },
    }


def write_summary(rows: Sequence[Dict[str, object]], output_root: Path) -> Path:
    path = output_root / "summary.csv"
    keys = [
        "dataset",
        "fits",
        "obs_code",
        "sources",
        "moving_sources",
        "threshold",
        "tracklets",
        "reportable_unknown",
        "known",
        "rejected",
        "first_designation",
        "last_designation",
        "next_designation",
        "mpc_report",
        "candidates_csv",
        "blink",
        "known_overlay",
        "marked_overview",
        "products",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})
    return path


def write_submission_text(rows: Sequence[Dict[str, object]], output_root: Path, cfg: Config) -> Path:
    path = output_root / cfg.submission_txt_name
    lines = [
        "沪中天联IASC疑似目标汇总",
        "注：编号先填自己姓名缩写字母，再按照自己找的目标依次编4位数号码，从0001开始。",
        "（ZJY, ZHC, LJY, ZTP, MYS, ZXT, LSR）",
        "",
        cfg.batch_label,
    ]
    for row in rows:
        block = row.get("_submission")
        if not isinstance(block, dict) or not block.get("targets"):
            continue
        lines.append("")
        lines.append(f"{block['dataset']}：")
        for target in block["targets"]:
            lines.append(str(target["designation"]))
        lines.extend(block["header_lines"])
        for target in block["targets"]:
            lines.extend(target["mpc_lines"])
            if target.get("orbit"):
                lines.append(f"[{target['designation']}轨道模拟图：{target['orbit']}]")
        if block.get("marked_overview"):
            lines.append(f"[标有自己目标的图集截图：{block['marked_overview']}]")
        lines.append("----- end -----")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_submission_docx(rows: Sequence[Dict[str, object]], output_root: Path, cfg: Config) -> Optional[Path]:
    try:
        from docx import Document
        from docx.shared import Inches, Pt
        from docx.enum.text import WD_BREAK
    except Exception as exc:
        (output_root / "submission_docx_error.txt").write_text(str(exc) + "\n", encoding="utf-8")
        return None

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.line_spacing = 1.08

    styles = doc.styles
    if "MPCLine" not in styles:
        mpc_style = styles.add_style("MPCLine", 1)
    else:
        mpc_style = styles["MPCLine"]
    mpc_style.font.name = "Courier New"
    mpc_style.font.size = Pt(9)
    mpc_style.paragraph_format.space_before = Pt(0)
    mpc_style.paragraph_format.space_after = Pt(0)
    mpc_style.paragraph_format.line_spacing = 1.0

    title = doc.add_paragraph()
    title_run = title.add_run("沪中天联IASC疑似目标汇总")
    title_run.bold = True
    title_run.font.name = "Arial"
    title_run.font.size = Pt(18)
    title.paragraph_format.space_after = Pt(8)

    note = doc.add_paragraph()
    note.add_run("注：编号先填自己姓名缩写字母，再按照自己找的目标依次编4位数号码，从0001开始。（ZJY, ZHC, LJY, ZTP, MYS, ZXT, LSR）")
    note.paragraph_format.space_after = Pt(8)

    batch = doc.add_paragraph()
    batch_run = batch.add_run(cfg.batch_label)
    batch_run.bold = True
    batch_run.font.size = Pt(14)
    batch.paragraph_format.space_after = Pt(8)

    first_dataset = True
    for row in rows:
        block = row.get("_submission")
        if not isinstance(block, dict) or not block.get("targets"):
            continue
        if not first_dataset:
            doc.add_paragraph()
        first_dataset = False

        dataset_p = doc.add_paragraph()
        dataset_run = dataset_p.add_run(f"{block['dataset']}：")
        dataset_run.bold = True
        dataset_run.underline = True
        dataset_run.font.size = Pt(12)
        dataset_p.paragraph_format.space_before = Pt(6)
        dataset_p.paragraph_format.space_after = Pt(3)

        for target in block["targets"]:
            p = doc.add_paragraph()
            run = p.add_run(str(target["designation"]))
            run.bold = True
            p.paragraph_format.space_after = Pt(0)

        for line in block["header_lines"]:
            doc.add_paragraph(line, style="MPCLine")

        for target in block["targets"]:
            for line in target["mpc_lines"]:
                doc.add_paragraph(line, style="MPCLine")
            orbit = target.get("orbit")
            if orbit and Path(orbit).exists():
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(4)
                p.add_run().add_picture(orbit, width=Inches(4.7))

        overview = block.get("marked_overview")
        if overview and Path(overview).exists():
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            p.add_run().add_picture(overview, width=Inches(6.2))

        end_p = doc.add_paragraph("----- end -----")
        end_p.paragraph_format.space_before = Pt(4)
        end_p.paragraph_format.space_after = Pt(8)

    path = output_root / cfg.submission_docx_name
    doc.save(path)
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automated IASC asteroid finder")
    parser.add_argument("--root", default=".", help="Root folder containing FITS image-set folders")
    parser.add_argument("--output", default=None, help="Output folder, default: <root>/IASC_Auto_Results")
    parser.add_argument("--prefix", default="ZXT", help="3-letter IASC designation prefix")
    parser.add_argument("--obs-code", default="auto", help="MPC observatory code, or auto")
    parser.add_argument("--observer-names", default="J. Bulger, T. Lowe, A. Schultz, M. Willman")
    parser.add_argument("--measurer-names", default="T. Vorobjov, PS1 Science Consortium")
    parser.add_argument("--batch-label", default="5.22第二批", help="Heading used in the consolidated submission document")
    parser.add_argument("--no-submission-doc", action="store_true", help="Skip consolidated DOCX/TXT submission document generation")
    parser.add_argument("--source-threshold", type=float, default=8.5, help="Residual SNR threshold; lower is more sensitive and noisier")
    parser.add_argument("--max-sources-per-frame", type=int, default=9000)
    parser.add_argument("--residual-source-limit", type=int, default=250, help="Raise threshold automatically until each frame is at or below this many residual sources")
    parser.add_argument("--no-local-background", action="store_true", help="Disable tile-wise background/noise modelling")
    parser.add_argument("--background-tile-px", type=int, default=128, help="Tile size for local background radiation/noise modelling")
    parser.add_argument("--high-noise-ratio", type=float, default=4.0, help="Reject detections in local noise above this multiple of global residual noise")
    parser.add_argument("--no-streak-mask", action="store_true", help="Disable bright elongated spacecraft/satellite streak masking")
    parser.add_argument("--streak-sigma", type=float, default=7.5, help="Residual SNR used to identify bright elongated streak artifacts")
    parser.add_argument("--max-core-fraction", type=float, default=0.78, help="Reject compact radiation spikes with too much flux in the central pixel")
    parser.add_argument("--spacecraft-speed-px-hr", type=float, default=300.0, help="Track-level speed threshold for spacecraft/satellite-like fast movers")
    parser.add_argument("--min-track-span-px", type=float, default=2.5, help="Reject tracks whose total motion span is smaller than this")
    parser.add_argument("--min-median-radius-px", type=float, default=0.9, help="Reject tracks whose median PSF radius is too compact")
    parser.add_argument("--large-motion-span-px", type=float, default=35.0, help="Protect reliable large-span movers above this total image motion")
    parser.add_argument("--large-motion-min-snr", type=float, default=7.0, help="Minimum per-frame SNR for large-motion direction-outlier protection")
    parser.add_argument("--large-motion-min-positive-pixels", type=int, default=15, help="Minimum median positive-pixel support for large-motion protection")
    parser.add_argument("--no-large-motion-recovery", action="store_true", help="Disable low-threshold recovery pass for reliable large-motion candidates")
    parser.add_argument("--large-motion-recovery-threshold", type=float, default=7.0, help="Residual SNR threshold for the large-motion recovery pass")
    parser.add_argument("--large-motion-recovery-source-limit", type=int, default=120, help="Raise recovery threshold until each frame has at most this many sources")
    parser.add_argument("--no-direction-consensus", action="store_true", help="Disable image-set dominant motion direction filtering")
    parser.add_argument("--direction-min-tracks", type=int, default=5, help="Minimum reportable candidates needed before dominant direction filtering can activate")
    parser.add_argument("--direction-tolerance-deg", type=float, default=35.0, help="Maximum angular deviation from the dominant image-set motion direction")
    parser.add_argument("--known", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--orbit-backend", choices=["auto", "web", "local", "observed", "none"], default="auto", help="Orbit product source; auto tries Project Pluto online Find_Orb then local fo64")
    parser.add_argument("--find-orb-dir", default=None, help="Folder containing Project Pluto fo64.exe and Find_Orb support files")
    parser.add_argument("--find-orb-timeout", type=float, default=20.0, help="Timeout in seconds for each Find_Orb web/local orbit calculation")
    parser.add_argument("--dataset-limit", type=int, default=None, help="Process only the first N datasets")
    parser.add_argument("--dry-run", action="store_true", help="List datasets without processing")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    root = Path(args.root).resolve()
    output = Path(args.output).resolve() if args.output else root / "IASC_Auto_Results"
    prefix = args.prefix.strip().upper()
    if len(prefix) != 3 or not prefix.isalpha():
        raise SystemExit("--prefix must be exactly 3 letters, for example ZXT")
    cfg = Config(
        root=root,
        output_root=output,
        prefix=prefix,
        obs_code=args.obs_code,
        observer_names=args.observer_names,
        measurer_names=args.measurer_names,
        batch_label=args.batch_label,
        source_threshold=args.source_threshold,
        max_sources_per_frame=args.max_sources_per_frame,
        residual_source_limit=args.residual_source_limit,
        local_background=not args.no_local_background,
        background_tile_px=args.background_tile_px,
        high_noise_ratio=args.high_noise_ratio,
        streak_mask=not args.no_streak_mask,
        streak_sigma=args.streak_sigma,
        max_core_fraction=args.max_core_fraction,
        spacecraft_speed_px_hr=args.spacecraft_speed_px_hr,
        min_track_span_px=args.min_track_span_px,
        min_median_radius_px=args.min_median_radius_px,
        large_motion_span_px=args.large_motion_span_px,
        large_motion_min_snr=args.large_motion_min_snr,
        large_motion_min_positive_pixels=args.large_motion_min_positive_pixels,
        large_motion_recovery=not args.no_large_motion_recovery,
        large_motion_recovery_threshold=args.large_motion_recovery_threshold,
        large_motion_recovery_source_limit=args.large_motion_recovery_source_limit,
        direction_consensus=not args.no_direction_consensus,
        direction_min_tracks=args.direction_min_tracks,
        direction_tolerance_deg=args.direction_tolerance_deg,
        known_mode=args.known,
        orbit_backend=args.orbit_backend,
        find_orb_dir=Path(args.find_orb_dir).resolve() if args.find_orb_dir else None,
        find_orb_timeout_s=args.find_orb_timeout,
        dataset_limit=args.dataset_limit,
        dry_run=args.dry_run,
    )

    if Image is None:
        print("Warning: Pillow is not available; image products will not be generated.")

    dataset_dirs = discover_dataset_dirs(root)
    if cfg.dataset_limit:
        dataset_dirs = dataset_dirs[: cfg.dataset_limit]
    print(f"Found {len(dataset_dirs)} FITS image-set folders under {root}")
    if cfg.dry_run:
        for path in dataset_dirs:
            print(path)
        return 0
    output.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    designation_counter = 1
    for dataset_dir in dataset_dirs:
        try:
            row = process_dataset(dataset_dir, cfg, designation_counter)
            rows.append(row)
            try:
                designation_counter = int(row.get("next_designation", designation_counter))
            except Exception:
                pass
        except Exception as exc:
            print(f"\n[{dataset_dir.name}] ERROR: {exc}")
            rows.append({"dataset": dataset_dir.name, "error": str(exc)})
    summary = write_summary(rows, output)
    if not args.no_submission_doc:
        txt_path = write_submission_text(rows, output, cfg)
        docx_path = write_submission_docx(rows, output, cfg)
        print(f"\nSubmission TXT: {txt_path}")
        if docx_path:
            print(f"Submission DOCX: {docx_path}")
        else:
            print("Submission DOCX could not be generated; see submission_docx_error.txt")
    print(f"\nDone. Summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
