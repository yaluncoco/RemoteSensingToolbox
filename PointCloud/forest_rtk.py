"""RTK coordinate reference detection, geographic conversion and formatting.

Never fabricates a CRS. Coordinates are transformed to WGS84/CGCS2000 latitude
and longitude only when a CRS is embedded in the LAS/LAZ header, verified from
a sibling GoSLAM ControlPoint.txt, or explicitly selected by the user.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import struct

import numpy as np
from rasterio.crs import CRS
from rasterio.warp import transform as warp_transform


CRS_PRESETS: tuple[tuple[str, str], ...] = (
    ("", "自动识别（点云 CRS / ControlPoint）"),
    ("EPSG:4509", "EPSG:4509 · CGCS2000 北京 6°带 (CM 117°E)"),
    ("EPSG:4498", "EPSG:4498 · CGCS2000 6°带 20带含带号"),
    ("EPSG:4548", "EPSG:4548 · CGCS2000 3°带 CM 117°E"),
    ("EPSG:4527", "EPSG:4527 · CGCS2000 3°带 39带含带号"),
    ("EPSG:4526", "EPSG:4526 · CGCS2000 3°带 38带含带号"),
    ("EPSG:32650", "EPSG:32650 · WGS84 / UTM 50N"),
    ("EPSG:32649", "EPSG:32649 · WGS84 / UTM 49N"),
    ("EPSG:32651", "EPSG:32651 · WGS84 / UTM 51N"),
    ("EPSG:4490", "EPSG:4490 · CGCS2000 经纬度"),
    ("EPSG:4326", "EPSG:4326 · WGS84 经纬度"),
)

CRS_SOURCE_TEXT = {
    "las_header": "点云文件头 (LAS/LAZ VLR)",
    "control_point_txt": "ControlPoint.txt 校验匹配",
    "user_specified": "手动指定",
    "saved_default": "已保存默认坐标系（可切换）",
    "unknown": "未写入（请在上方选择坐标系）",
}


def _crs_label(crs: CRS) -> tuple[str, str]:
    epsg = crs.to_epsg()
    code = f"EPSG:{epsg}" if epsg else crs.to_string()
    name = ""
    wkt = crs.to_wkt()
    match = re.search(r'(?:PROJCS|PROJCRS|GEOGCS|GEOGCRS)\["([^"]+)"', wkt)
    if match:
        name = match.group(1)
    return code, name or code


def parse_crs_input(text: str) -> CRS | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    if raw.isdigit():
        raw = f"EPSG:{raw}"
    try:
        return CRS.from_user_input(raw)
    except Exception as exc:
        raise ValueError(f"无法识别的坐标系定义：{text}") from exc


def crs_from_las_header(header) -> CRS | None:
    """Parse WKT or GeoTIFF EPSG CRS from LAS/LAZ VLRs & EVLRs without pyproj."""
    records = list(getattr(header, "vlrs", []) or []) + list(getattr(header, "evlrs", []) or [])
    for vlr in records:
        if vlr.user_id != "LASF_Projection":
            continue
        if vlr.record_id == 2112:
            raw = vlr.record_data_bytes().split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
            if raw:
                try:
                    return CRS.from_wkt(raw)
                except Exception:
                    pass
    for vlr in records:
        if vlr.user_id != "LASF_Projection" or vlr.record_id != 34735:
            continue
        data = vlr.record_data_bytes()
        if len(data) < 8:
            continue
        _, _, _, count = struct.unpack_from("<4H", data, 0)
        keys = {}
        for index in range(count):
            offset = 8 + index * 8
            if offset + 8 > len(data):
                break
            key_id, tiff_tag, _cnt, value = struct.unpack_from("<4H", data, offset)
            if tiff_tag == 0:
                keys[key_id] = value
        for key_id in (3072, 2048):
            epsg = keys.get(key_id)
            if epsg and epsg != 32767:
                try:
                    return CRS.from_epsg(int(epsg))
                except Exception:
                    pass
    return None


def _nmea_to_degrees(value: float) -> float:
    sign = -1.0 if value < 0 else 1.0
    value = abs(value)
    if value <= 180.0:
        return sign * value
    degrees = math.floor(value / 100.0)
    minutes = value - degrees * 100.0
    return sign * (degrees + minutes / 60.0)


def parse_control_point_file(path: str | Path) -> dict | None:
    """Parse GoSLAM ControlPoint.txt and verify its Gauss-Kruger CRS to <1 m."""
    path = Path(path)
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    xyz_match = re.search(r"the\s+x,\s*y\s+and\s+z\s+is\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", text, re.I)
    gps_match = re.search(r"the\s+gps\s+x,\s*y\s+and\s+z\s+is\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", text, re.I)
    if not xyz_match or not gps_match:
        return None
    cp_x, cp_y, cp_z = map(float, xyz_match.groups())
    lat = _nmea_to_degrees(float(gps_match.group(1)))
    lon = _nmea_to_degrees(float(gps_match.group(2)))
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    deg_match = re.search(r"degree\s*:\s*(\d+)", text, re.I)
    ell_match = re.search(r"ellipsoid\s*:\s*([A-Za-z0-9_-]+)", text, re.I)
    degree = int(deg_match.group(1)) if deg_match else 6
    ellipsoid = (ell_match.group(1).lower() if ell_match else "cgcs2000")
    if degree == 6:
        zone = int(math.floor(lon / 6.0)) + 1
        cm = zone * 6 - 3
    elif degree == 3:
        zone = int(math.floor((lon + 1.5) / 3.0))
        cm = zone * 3
    else:
        return None
    has_zone_prefix = cp_x >= 1_000_000.0
    false_easting = zone * 1_000_000.0 + 500_000.0 if has_zone_prefix else 500_000.0
    candidates: list[CRS] = []
    if ellipsoid == "cgcs2000":
        # Prefer standard EPSG code when one matches.
        if degree == 6 and 13 <= zone <= 23:
            candidates.append(CRS.from_epsg((4491 + zone - 13) if has_zone_prefix else (4502 + zone - 13)))
        elif degree == 3 and 25 <= zone <= 45:
            candidates.append(CRS.from_epsg((4513 + zone - 25) if has_zone_prefix else (4534 + zone - 25)))
        candidates.append(CRS.from_proj4(
            f"+proj=tmerc +lat_0=0 +lon_0={cm} +k=1 +x_0={false_easting} +y_0=0 +ellps=GRS80 +units=m +no_defs"
        ))
    else:
        candidates.append(CRS.from_proj4(
            f"+proj=tmerc +lat_0=0 +lon_0={cm} +k=1 +x_0={false_easting} +y_0=0 +datum=WGS84 +units=m +no_defs"
        ))
    geo = CRS.from_epsg(4490 if ellipsoid == "cgcs2000" else 4326)
    for crs in candidates:
        try:
            tx, ty = warp_transform(geo, crs, [lon], [lat])
            error = math.hypot(tx[0] - cp_x, ty[0] - cp_y)
            if error < 1.0:
                code, name = _crs_label(crs)
                return {
                    "crs": code,
                    "crs_name": name,
                    "crs_wkt": crs.to_wkt(),
                    "crs_source": "control_point_txt",
                    "control_point_file": str(path),
                    "control_point_error_m": round(error, 4),
                    "control_point_xyz": [cp_x, cp_y, cp_z],
                    "control_point_lonlat": [round(lon, 8), round(lat, 8)],
                }
        except Exception:
            continue
    return None


def detect_crs(source_path: str | Path | None = None, header=None, explicit_crs: str = "") -> dict:
    """Resolve CRS from explicit input, LAS header, or sibling ControlPoint.txt."""
    if str(explicit_crs or "").strip():
        crs = parse_crs_input(explicit_crs)
        code, name = _crs_label(crs)
        return {"crs": code, "crs_name": name, "crs_wkt": crs.to_wkt(), "crs_source": "user_specified"}
    if header is not None:
        crs = crs_from_las_header(header)
        if crs is not None:
            code, name = _crs_label(crs)
            return {"crs": code, "crs_name": name, "crs_wkt": crs.to_wkt(), "crs_source": "las_header"}
    if source_path is not None:
        source = Path(source_path)
        folder = source if source.is_dir() else source.parent
        candidates = [folder / "ControlPoint.txt", folder.parent / "ControlPoint.txt"]
        if folder.parent.parent != folder.parent:
            candidates.append(folder.parent.parent / "ControlPoint.txt")
        for candidate in candidates:
            parsed = parse_control_point_file(candidate)
            if parsed is not None:
                return parsed
    return {"crs": "", "crs_name": "", "crs_wkt": "", "crs_source": "unknown"}


def project_to_lonlat(xs, ys, crs_text: str) -> tuple[list[float | None], list[float | None]]:
    """Transform projected/geographic X, Y arrays to WGS84 (longitude, latitude)."""
    xs_list = list(xs)
    ys_list = list(ys)
    if not xs_list or not str(crs_text or "").strip():
        return [None] * len(xs_list), [None] * len(ys_list)
    crs = parse_crs_input(crs_text)
    if crs is None:
        return [None] * len(xs_list), [None] * len(ys_list)
    valid_idx = [i for i, (x, y) in enumerate(zip(xs_list, ys_list))
                 if x not in (None, "") and y not in (None, "") and np.isfinite(float(x)) and np.isfinite(float(y))]
    lons: list[float | None] = [None] * len(xs_list)
    lats: list[float | None] = [None] * len(ys_list)
    if not valid_idx:
        return lons, lats
    in_x = [float(xs_list[i]) for i in valid_idx]
    in_y = [float(ys_list[i]) for i in valid_idx]
    out_lon, out_lat = warp_transform(crs, CRS.from_epsg(4326), in_x, in_y)
    for idx, lon, lat in zip(valid_idx, out_lon, out_lat):
        if np.isfinite(lon) and np.isfinite(lat) and -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0:
            lons[idx] = float(lon)
            lats[idx] = float(lat)
    return lons, lats


def convert_point_to_lonlat(x: float | None, y: float | None, crs_text: str) -> tuple[str, float | None, float | None]:
    """Convert one projected point to (status, lon, lat) with explicit error reason."""
    if x in (None, "") or y in (None, ""):
        return "missing_xy", None, None
    if not str(crs_text or "").strip():
        return "no_crs", None, None
    try:
        lons, lats = project_to_lonlat([float(x)], [float(y)], crs_text)
    except Exception as exc:
        if "domain" in str(exc).lower():
            return "out_of_domain", None, None
        return "error", None, None
    if lons[0] is None or lats[0] is None:
        return "out_of_domain", None, None
    return "ok", lons[0], lats[0]


def format_dms(value: float, positive: str, negative: str) -> str:
    hemi = positive if value >= 0 else negative
    abs_val = abs(value)
    deg = int(abs_val)
    rem = (abs_val - deg) * 60.0
    minute = int(rem)
    sec = (rem - minute) * 60.0
    return f"{deg}°{minute:02d}′{sec:05.2f}″ {hemi}"


def format_lonlat(value: float | None, axis: str, multiline: bool = False) -> str:
    if value is None or value == "":
        return "—"
    v = float(value)
    pos, neg = ("E", "W") if axis == "lon" else ("N", "S")
    hemi = pos if v >= 0 else neg
    sep = "\n" if multiline else " "
    dms = format_dms(v, pos, neg)
    return f"{abs(v):.6f}° {hemi}{sep}({dms})"
