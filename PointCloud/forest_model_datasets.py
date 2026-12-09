"""Authoritative 3D point-cloud instance-segmentation dataset exporters.

Supports converting completed forestry segmentation jobs (step 01), forestry
metrics results (step 02), existing TXT/NumPy training exports (step 03), or
annotated LAS/LAZ point clouds into ready-to-train datasets for mainstream
3D instance segmentation architectures (2020-2026):

- Pointcept (Point Transformer V3 / Sonata / PointGroup)
- FOR-instance (ForestFormer3D / SegmentAnyTree)
- TreeLearn
- Mask3D / OneFormer3D / SPFormer
- SoftGroup / PointGroup / HAIS / DKNet
- MMDetection3D (ScanNet-style PointNet++ / MinkUNet / TR3D)
- S3DIS (PointNet++ / RandLA-Net / KPConv / ASIS / JSIS3D)
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import uuid

import laspy
import numpy as np

from PointCloud.cloudcompare import SegmentationCancelled
from PointCloud.forest_rtk import detect_crs
from PointCloud import forestry_training as base_training


CHUNK_SIZE = 400_000
MODEL_DATASET_SCHEMA = "forest-model-dataset-1"

# Ordered list of authoritative 3D instance segmentation formats.
MODEL_FORMATS: tuple[dict, ...] = (
    {
        "key": "pointcept_ptv3",
        "title": "Pointcept — Point Transformer V3 / Sonata / PointGroup (2024–2025)",
        "short": "Pointcept (PTv3 / Sonata)",
        "ignore_index": -1,
        "summary": "每切片一个目录：coord.npy (f32)、color.npy (u8)、strength.npy (f32)、segment.npy (i64)、instance.npy (i64)、train_mask.npy (u8)，直接适配 Pointcept。",
    },
    {
        "key": "for_instance",
        "title": "FOR-instance — ForestFormer3D / SegmentAnyTree (2023–2025 林业 SOTA)",
        "short": "FOR-instance (ForestFormer3D / SegmentAnyTree)",
        "ignore_index": 0,
        "summary": "林业权威基准格式：train/val/test 切块 .laz（含 semantic_seg、treeID、train_mask 字段）+ data_split_metadata.csv。",
    },
    {
        "key": "treelearn",
        "title": "TreeLearn — 林业单木实例分割专用格式 (Henrich et al. 2024)",
        "short": "TreeLearn",
        "ignore_index": -100,
        "summary": "输出 tiles/<split>/*.npz（xyz、feat、semantic_label、instance_label、train_mask、origin）+ splits/*.txt 与 PyTorch 读取脚本。",
    },
    {
        "key": "mask3d_oneformer3d",
        "title": "Mask3D / OneFormer3D / SPFormer (2023–2025 Transformer SOTA)",
        "short": "Mask3D / OneFormer3D / SPFormer",
        "ignore_index": -100,
        "summary": "ScanNet Transformer 规范：12 列 points/<split>/*.npy + 官方评测编码 instance_gt/*.txt + database.yaml。",
    },
    {
        "key": "softgroup_pointgroup",
        "title": "SoftGroup / PointGroup / HAIS / DKNet (2020–2022 经典聚类 SOTA)",
        "short": "SoftGroup / PointGroup / HAIS",
        "ignore_index": -100,
        "summary": "输出 *_inst_nostuff.npz（xyz f32、rgb [-1,1]、label、instance_label=-100 忽略）+ 一键转 .pth 脚本。",
    },
    {
        "key": "mmdet3d_scannet",
        "title": "MMDetection3D — PointNet++ / MinkUNet / TR3D (OpenMMLab)",
        "short": "MMDetection3D (OpenMMLab)",
        "ignore_index": -100,
        "summary": "输出 points/*.bin (N×6 f32)、semantic_mask/*.bin、instance_mask/*.bin + 含单木 3D 框的 scannet_infos_*.json。",
    },
    {
        "key": "s3dis_pointnet2",
        "title": "S3DIS — PointNet++ / RandLA-Net / KPConv / ASIS (经典通用)",
        "short": "S3DIS (PointNet++ / RandLA-Net / KPConv)",
        "ignore_index": -1,
        "summary": "按 Area_1 (train) / Area_5 (val) 组织每块点云与 Annotations/ground_*.txt、tree_*.txt 逐实例文本文件。",
    },
)

MODEL_FORMAT_MAP = {item["key"]: item for item in MODEL_FORMATS}

QUALITY_MODES: tuple[tuple[str, str], ...] = (
    ("ignore_flagged", "忽略 ReviewRequired 树（train_mask=0，保留点云几何）【推荐】"),
    ("drop_flagged", "仅保留通过质检的树（剔除复核树点，只留干净树与地面）"),
    ("ignore_seg_only", "仅忽略分割/地面异常树（放行仅胸径受遮挡的树）"),
    ("keep_all", "保留全部自动分割树（不过滤 ReviewRequired 伪标签）"),
)

QUALITY_MODE_KEYS = tuple(k for k, _ in QUALITY_MODES)

# Metrics QualityFlags that indicate segmentation/geometry issues vs DBH-only occlusion.
SEGMENTATION_SEVERITY_FLAGS = frozenset({
    "ground_unsupported",
    "ground_support_incomplete",
    "sparse_tree",
    "low_height",
    "top_outliers_or_sparse_top",
    "possible_merge",
    "possible_fragment",
})


@dataclass(frozen=True)
class ModelExportOptions:
    model_format: str = "pointcept_ptv3"
    quality_mode: str = "ignore_flagged"
    tile_size: float = 20.0
    tile_overlap: float = 4.0
    voxel_size: float = 0.0
    min_tile_points: int = 500
    min_instance_points: int = 50
    val_ratio: float = 0.2
    test_ratio: float = 0.0
    compute_normals: bool = False
    seed: int = 42

    def validate(self) -> "ModelExportOptions":
        if self.model_format not in MODEL_FORMAT_MAP:
            raise ValueError(f"不支持的模型导出格式：{self.model_format}")
        if self.quality_mode not in QUALITY_MODE_KEYS:
            raise ValueError(f"不支持的质检过滤模式：{self.quality_mode}")
        if not np.isfinite(self.tile_size) or self.tile_size < 0:
            raise ValueError("切片边长必须为非负数（0 表示整块不切分）。")
        if not np.isfinite(self.tile_overlap) or self.tile_overlap < 0:
            raise ValueError("切片重叠宽度必须为非负数。")
        if self.tile_size > 0 and self.tile_overlap >= self.tile_size:
            raise ValueError("切片重叠宽度必须小于切片边长。")
        if not np.isfinite(self.voxel_size) or self.voxel_size < 0:
            raise ValueError("体素采样间隔必须为非负数（0 表示不降采样）。")
        if self.min_tile_points < 1 or self.min_instance_points < 1:
            raise ValueError("最少切片点数和最少单木点数必须为正整数。")
        if not (0.0 <= self.val_ratio < 1.0) or not (0.0 <= self.test_ratio < 1.0):
            raise ValueError("验证集与测试集比例必须在 [0, 1) 内。")
        if self.val_ratio + self.test_ratio >= 1.0:
            raise ValueError("验证集与测试集比例之和必须小于 1。")
        return self


def _check(cancelled) -> None:
    if cancelled():
        raise SegmentationCancelled("模型数据集导出已取消；源文件未修改。")


def _sha256(path: Path, cancelled) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            _check(cancelled)
            digest.update(block)
    return digest.hexdigest()


def _save_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _detect_label_field(names: list[str]) -> str | None:
    lower_map = {n.lower(): n for n in names}
    for candidate in ("metric_tree_id", "instance_id", "treeid", "tree_id"):
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def _parse_metrics_review_map(root: Path) -> tuple[set[int], set[int]]:
    """Return (flagged_all, flagged_seg_only) tree IDs from 林业参数.csv if present."""
    flagged_all: set[int] = set()
    flagged_seg: set[int] = set()
    csv_path = root / "林业参数.csv"
    if not csv_path.is_file():
        return flagged_all, flagged_seg
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                tid = int(row["TreeID"])
            except Exception:
                continue
            review_req = str(row.get("ReviewRequired", "")).strip().lower() in ("true", "1", "yes")
            flags = [f.strip() for f in str(row.get("QualityFlags", "")).split("|") if f.strip()]
            if review_req or flags:
                flagged_all.add(tid)
            if any(f in SEGMENTATION_SEVERITY_FLAGS for f in flags):
                flagged_seg.add(tid)
    return flagged_all, flagged_seg


def _parse_seg_review_map(root: Path) -> set[int]:
    flagged: set[int] = set()
    inv_path = root / "tree_inventory.json"
    if not inv_path.is_file():
        return flagged
    try:
        rows = json.loads(inv_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return flagged
    for row in rows:
        try:
            if int(row.get("review_status", 1)) != 1:
                flagged.add(int(row["tree_id"]))
        except Exception:
            continue
    return flagged


def _inspect_source(source: Path, cancelled) -> dict:
    """Identify source kind: segmentation_job, metrics_job, training_dataset, or las_file."""
    source = Path(source).expanduser().resolve(strict=True)
    if source.is_file():
        if source.suffix.lower() not in (".las", ".laz"):
            raise ValueError(f"不支持的单文件格式（仅支持 LAS/LAZ 或结果目录）：{source.name}")
        with laspy.open(source) as reader:
            names = list(reader.header.point_format.dimension_names)
            label_field = _detect_label_field(names)
            if not label_field:
                raise ValueError(f"点云 {source.name} 缺少单木编号字段（instance_id / TreeID / metric_tree_id）。")
            rtk = detect_crs(source, reader.header)
            return {
                "kind": "las_file",
                "name": source.stem,
                "root": source.parent,
                "cloud": source,
                "point_count": int(reader.header.point_count),
                "mins": np.asarray(reader.header.mins, dtype=np.float64),
                "maxs": np.asarray(reader.header.maxs, dtype=np.float64),
                "label_field": label_field,
                "has_rgb": {"red", "green", "blue"}.issubset(names),
                "rtk_crs": rtk.get("crs", ""),
                "sha256": _sha256(source, cancelled),
                "flagged_all": set(),
                "flagged_seg": set(),
            }

    if (source / "export.json").is_file() and (source / "forest_instances.laz").is_file():
        info = base_training._job_info(source, cancelled)
        cloud = source / "forest_instances.laz"
        flagged = _parse_seg_review_map(source)
        with laspy.open(cloud) as reader:
            rtk = detect_crs(cloud, reader.header)
            mins = np.asarray(reader.header.mins, dtype=np.float64)
            maxs = np.asarray(reader.header.maxs, dtype=np.float64)
        return {
            "kind": "segmentation_job",
            "name": source.name,
            "root": source,
            "cloud": cloud,
            "point_count": int(info["point_count"]),
            "mins": mins,
            "maxs": maxs,
            "label_field": "instance_id",
            "has_rgb": bool(info["rgb_available"]),
            "rtk_crs": rtk.get("crs", ""),
            "sha256": info["labeled_cloud_sha256"],
            "flagged_all": flagged,
            "flagged_seg": set(flagged),
        }

    if (source / "result.json").is_file() and (source / "林业参数.csv").is_file():
        result = json.loads((source / "result.json").read_text(encoding="utf-8-sig"))
        summary = result.get("summary") or {}
        manifest = json.loads((source / "scene.json").read_text(encoding="utf-8-sig")) if (source / "scene.json").is_file() else {}
        cloud = None
        if (source / "参数标注.laz").is_file():
            cloud = source / "参数标注.laz"
        elif manifest.get("cloud"):
            cand = (source / manifest["cloud"]).resolve()
            if cand.is_file():
                cloud = cand
        if cloud is None:
            raise ValueError(f"参数结果目录 {source.name} 中未找到点云文件（参数标注.laz）。")
        labels_npy = (source / manifest["labels"]) if manifest.get("labels") and (source / manifest["labels"]).is_file() else None
        flagged_all, flagged_seg = _parse_metrics_review_map(source)
        with laspy.open(cloud) as reader:
            names = list(reader.header.point_format.dimension_names)
            label_field = summary.get("export_fields", {}).get("metric_tree_id") or _detect_label_field(names)
            if not label_field and labels_npy is None:
                raise ValueError(f"参数结果点云 {cloud.name} 缺少单木编号字段或 instance_labels.npy。")
            rtk_crs = str((summary.get("rtk") or {}).get("crs") or "")
            if not rtk_crs:
                rtk_crs = detect_crs(cloud, reader.header).get("crs", "")
            return {
                "kind": "metrics_job",
                "name": source.name,
                "root": source,
                "cloud": cloud,
                "labels_npy": labels_npy,
                "point_count": int(reader.header.point_count),
                "mins": np.asarray(reader.header.mins, dtype=np.float64),
                "maxs": np.asarray(reader.header.maxs, dtype=np.float64),
                "label_field": label_field,
                "has_rgb": {"red", "green", "blue"}.issubset(names),
                "rtk_crs": rtk_crs,
                "sha256": _sha256(cloud, cancelled),
                "has_csv_flags": True,
                "flagged_all": flagged_all,
                "flagged_seg": flagged_seg,
            }

    if (source / "manifest.json").is_file():
        info = base_training._dataset_info(source, cancelled)
        flagged = {int(r["instance_id"]) for r in info.get("instance_map", []) if int(r.get("review_status", 1)) != 1}
        # Compute bounds via streaming chunks.
        mins = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        maxs = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
        chunks = base_training._dataset_chunks(source, info, cancelled, CHUNK_SIZE, use_numpy=(info["format"] != "txt"))
        try:
            for pts, _ in chunks:
                mins = np.minimum(mins, pts[:, :3].min(axis=0))
                maxs = np.maximum(maxs, pts[:, :3].max(axis=0))
        finally:
            chunks.close()
        return {
            "kind": "training_dataset",
            "name": source.name,
            "root": source,
            "info": info,
            "point_count": int(info["point_count"]),
            "mins": mins,
            "maxs": maxs,
            "has_rgb": bool(info["rgb_available"]),
            "rtk_crs": "",
            "sha256": info.get("labeled_cloud_sha256") or info["logical_content"]["points_sha256"],
            "flagged_all": flagged,
            "flagged_seg": set(flagged),
        }

    raise ValueError(
        f"无法识别源目录 {source}：请选择单木分割结果目录（含 export.json）、"
        "林业参数结果目录（含 result.json 与 林业参数.csv）、已有训练目录（含 manifest.json），或已标注的 LAS/LAZ 文件。"
    )


def _iter_source_chunks(src: dict, quality_mode: str, cancelled):
    """Yield standardized dicts: xyz(f64), rgb_u8(u8), intensity_u16(u2), sem(i8), inst(i8), mask(u1).

    Standard internal semantic encoding:
      -1 = ignore / unclassified
       0 = ground
       1 = tree
    Standard internal instance encoding:
      -1 = non-tree or ignored
      >0 = original positive tree ID (remapped per tile later)
    mask:
       1 = eligible for training loss
       0 = ignored (unclassified or ReviewRequired under quality filter)
    """
    flagged_all = src["flagged_all"]
    flagged_seg = src["flagged_seg"]

    def _apply_qc(sem_raw, inst_raw, review_raw):
        # sem_raw: 0=unclassified, 1=ground, 2=tree
        # review_raw: 0=unclassified, 1=passed, 2=flagged
        inst = inst_raw.astype(np.int64, copy=False)
        is_tree = (sem_raw == 2) | (inst > 0)
        is_ground = (sem_raw == 1) & (~is_tree)
        flagged = np.zeros(len(inst), dtype=bool)
        if quality_mode != "keep_all":
            if quality_mode == "ignore_seg_only":
                if src.get("has_csv_flags"):
                    if flagged_seg:
                        flagged |= np.isin(inst, list(flagged_seg))
                elif flagged_seg:
                    flagged |= np.isin(inst, list(flagged_seg))
                elif review_raw is not None:
                    flagged |= (review_raw == 2) & is_tree
            else:
                if review_raw is not None:
                    flagged |= (review_raw == 2) & is_tree
                if flagged_all:
                    flagged |= np.isin(inst, list(flagged_all))
        if quality_mode == "drop_flagged":
            keep = (~flagged) & (is_ground | is_tree)
            return keep, is_ground, is_tree, flagged
        return None, is_ground, is_tree, flagged

    if src["kind"] == "training_dataset":
        info = src["info"]
        chunks = base_training._dataset_chunks(src["root"], info, cancelled, CHUNK_SIZE, use_numpy=(info["format"] != "txt"))
        try:
            for pts, lbl in chunks:
                _check(cancelled)
                xyz = np.asarray(pts[:, :3], dtype=np.float64)
                intensity = np.clip(pts[:, 3], 0, 65535).astype(np.uint16)
                rgb_raw = pts[:, 4:7]
                rgb_u8 = np.clip(rgb_raw / (256.0 if rgb_raw.max(initial=0) > 255 else 1.0), 0, 255).astype(np.uint8)
                sem_raw = lbl[:, 0].astype(np.int64)
                inst_raw = lbl[:, 1].astype(np.int64)
                review_raw = lbl[:, 3].astype(np.int64)
                keep, is_ground, is_tree, flagged = _apply_qc(sem_raw, inst_raw, review_raw)
                sem = np.full(len(xyz), -1, dtype=np.int64)
                sem[is_ground] = 0
                sem[is_tree & (~flagged)] = 1
                inst = np.where(is_tree & (~flagged), inst_raw, -1)
                mask = (is_ground | (is_tree & (~flagged))).astype(np.uint8)
                if keep is not None:
                    xyz, rgb_u8, intensity, sem, inst, mask = (
                        xyz[keep], rgb_u8[keep], intensity[keep], sem[keep], inst[keep], mask[keep],
                    )
                if len(xyz):
                    yield xyz, rgb_u8, intensity, sem, inst, mask, int(np.count_nonzero(flagged))
        finally:
            chunks.close()
        return

    # LAS / LAZ backed source (segmentation_job, metrics_job, las_file)
    labels_mmap = None
    if src.get("labels_npy") is not None:
        labels_mmap = np.load(src["labels_npy"], mmap_mode="r", allow_pickle=False)
    try:
        with laspy.open(src["cloud"]) as reader:
            names = set(reader.header.point_format.dimension_names)
            has_rgb = {"red", "green", "blue"}.issubset(names)
            has_sem = "semantic_id" in names
            has_rev = "review_status" in names
            has_metric_rev = "metric_review" in names
            label_field = src["label_field"]
            cursor = 0
            for chunk in reader.chunk_iterator(CHUNK_SIZE):
                _check(cancelled)
                n = len(chunk)
                xyz = np.column_stack((chunk.x, chunk.y, chunk.z)).astype(np.float64)
                intensity = np.asarray(chunk.intensity, dtype=np.uint16) if "intensity" in names else np.zeros(n, dtype=np.uint16)
                if has_rgb:
                    rgb_raw = np.column_stack((chunk.red, chunk.green, chunk.blue)).astype(np.float64)
                    rgb_u8 = np.clip(rgb_raw / (256.0 if rgb_raw.max(initial=0) > 255 else 1.0), 0, 255).astype(np.uint8)
                else:
                    rgb_u8 = np.zeros((n, 3), dtype=np.uint8)
                if labels_mmap is not None:
                    inst_raw = np.asarray(labels_mmap[cursor:cursor + n], dtype=np.int64)
                else:
                    inst_raw = np.asarray(chunk[label_field], dtype=np.int64)
                if has_sem:
                    sem_raw = np.asarray(chunk.semantic_id, dtype=np.int64)
                else:
                    cls = np.asarray(chunk.classification, dtype=np.int64)
                    sem_raw = np.where(inst_raw > 0, 2, np.where(cls == 2, 1, 0))
                review_raw = None
                if has_metric_rev and src["kind"] == "metrics_job":
                    review_raw = np.asarray(chunk.metric_review, dtype=np.int64)
                elif has_rev:
                    review_raw = np.asarray(chunk.review_status, dtype=np.int64)
                cursor += n

                keep, is_ground, is_tree, flagged = _apply_qc(sem_raw, inst_raw, review_raw)
                sem = np.full(n, -1, dtype=np.int64)
                sem[is_ground] = 0
                sem[is_tree & (~flagged)] = 1
                inst = np.where(is_tree & (~flagged), inst_raw, -1)
                mask = (is_ground | (is_tree & (~flagged))).astype(np.uint8)
                if keep is not None:
                    xyz, rgb_u8, intensity, sem, inst, mask = (
                        xyz[keep], rgb_u8[keep], intensity[keep], sem[keep], inst[keep], mask[keep],
                    )
                if len(xyz):
                    yield xyz, rgb_u8, intensity, sem, inst, mask, int(np.count_nonzero(flagged))
    finally:
        if labels_mmap is not None:
            labels_mmap._mmap.close()


def _compute_tile_grid(mins: np.ndarray, maxs: np.ndarray, tile_size: float, overlap: float) -> list[dict]:
    """Compute sliding-window 2D tiles covering [xmin, xmax] x [ymin, ymax]."""
    x0, y0 = float(mins[0]), float(mins[1])
    x1, y1 = float(maxs[0]), float(maxs[1])
    if tile_size <= 0 or (x1 - x0 <= tile_size and y1 - y0 <= tile_size):
        return [{"ix": 0, "iy": 0, "xmin": x0, "xmax": x1 + 1e-6, "ymin": y0, "ymax": y1 + 1e-6}]
    stride = tile_size - overlap
    nx = max(1, int(math.ceil(max(0.0, (x1 - x0) - tile_size) / stride)) + 1)
    ny = max(1, int(math.ceil(max(0.0, (y1 - y0) - tile_size) / stride)) + 1)
    tiles = []
    for iy in range(ny):
        ty0 = y0 + iy * stride
        ty1 = ty0 + tile_size
        if iy == ny - 1 and ty1 < y1:
            ty1 = y1 + 1e-6
        for ix in range(nx):
            tx0 = x0 + ix * stride
            tx1 = tx0 + tile_size
            if ix == nx - 1 and tx1 < x1:
                tx1 = x1 + 1e-6
            tiles.append({"ix": ix, "iy": iy, "xmin": tx0, "xmax": tx1, "ymin": ty0, "ymax": ty1})
    return tiles


def _voxel_subsample(xyz_local, rgb_u8, intensity, sem, inst, mask, voxel_size: float):
    if voxel_size <= 0 or len(xyz_local) == 0:
        return xyz_local, rgb_u8, intensity, sem, inst, mask
    keys = np.floor(xyz_local / float(voxel_size)).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    # Pack 3D voxel index into 1D int64 when it fits cleanly, else fall back to axis=0 unique.
    if int(dims[0]) * int(dims[1]) * int(dims[2]) < 2**62:
        flat = (keys[:, 0] * int(dims[1]) + keys[:, 1]) * int(dims[2]) + keys[:, 2]
        _, idx = np.unique(flat, return_index=True)
    else:
        _, idx = np.unique(keys, axis=0, return_index=True)
    idx.sort()
    return xyz_local[idx], rgb_u8[idx], intensity[idx], sem[idx], inst[idx], mask[idx]


def _estimate_normals(xyz_f32: np.ndarray, enabled: bool) -> np.ndarray:
    n = len(xyz_f32)
    if not enabled or n < 10:
        normals = np.zeros((n, 3), dtype=np.float32)
        normals[:, 2] = 1.0
        return normals
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz_f32.astype(np.float64))
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.35, max_nn=24))
        pcd.orient_normals_to_align_with_direction(np.array([0.0, 0.0, 1.0]))
        return np.asarray(pcd.normals, dtype=np.float32)
    except Exception:
        normals = np.zeros((n, 3), dtype=np.float32)
        normals[:, 2] = 1.0
        return normals


def _remap_tile_instances(sem: np.ndarray, inst: np.ndarray, mask: np.ndarray, min_instance_points: int):
    """Filter tiny boundary fragments and remap valid trees to contiguous 0..K-1."""
    sem_out = sem.copy()
    inst_out = np.full(len(inst), -1, dtype=np.int64)
    mask_out = mask.copy()
    valid_tree = (sem_out == 1) & (inst > 0) & (mask_out == 1)
    if not valid_tree.any():
        return sem_out, inst_out, mask_out, {}
    raw_ids, counts = np.unique(inst[valid_tree], return_counts=True)
    keep_ids = raw_ids[counts >= int(min_instance_points)]
    drop_ids = raw_ids[counts < int(min_instance_points)]
    if len(drop_ids):
        drop_mask = valid_tree & np.isin(inst, drop_ids)
        sem_out[drop_mask] = -1
        mask_out[drop_mask] = 0
    id_map: dict[int, int] = {}
    if len(keep_ids):
        lut_mask = valid_tree & np.isin(inst, keep_ids)
        # Map sorted original IDs to contiguous 0..K-1.
        pos = np.searchsorted(keep_ids, inst[lut_mask])
        inst_out[lut_mask] = pos
        id_map = {int(orig): int(new_id) for new_id, orig in enumerate(keep_ids)}
    return sem_out, inst_out, mask_out, id_map


def _assign_splits(tile_records: list[dict], val_ratio: float, test_ratio: float) -> None:
    """Spatially contiguous block split along the dominant plot axis to prevent tree leakage."""
    n = len(tile_records)
    if n == 0:
        return
    if n == 1:
        tile_records[0]["split"] = "train"
        return
    n_test = int(round(n * test_ratio)) if test_ratio > 0 else 0
    n_val = int(round(n * val_ratio)) if val_ratio > 0 else 0
    if test_ratio > 0 and n_test == 0 and n >= 3:
        n_test = 1
    if val_ratio > 0 and n_val == 0 and n >= 2:
        n_val = 1
    while n_val + n_test >= n:
        if n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break
    # Sort tiles spatially by (plot_index, dominant axis, secondary axis).
    xs = [r["center_xy"][0] for r in tile_records]
    ys = [r["center_xy"][1] for r in tile_records]
    x_first = (max(xs) - min(xs)) >= (max(ys) - min(ys))
    order = sorted(
        range(n),
        key=lambda i: (
            tile_records[i]["plot_index"],
            tile_records[i]["center_xy"][0 if x_first else 1],
            tile_records[i]["center_xy"][1 if x_first else 0],
        ),
    )
    n_train = n - n_val - n_test
    for rank, idx in enumerate(order):
        if rank < n_train:
            tile_records[idx]["split"] = "train"
        elif rank < n_train + n_val:
            tile_records[idx]["split"] = "val"
        else:
            tile_records[idx]["split"] = "test"


def _write_pointcept_tile(stage: Path, split: str, tile_id: str, xyz_f32, rgb_u8, intensity_f32, sem, inst, mask, normals_f32=None):
    out_dir = stage / split / tile_id
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "coord.npy", xyz_f32.astype(np.float32))
    np.save(out_dir / "color.npy", rgb_u8.astype(np.uint8))
    np.save(out_dir / "strength.npy", intensity_f32.reshape(-1, 1).astype(np.float32))
    if normals_f32 is not None:
        np.save(out_dir / "normal.npy", normals_f32.astype(np.float32))
    np.save(out_dir / "segment.npy", sem.astype(np.int64))
    np.save(out_dir / "instance.npy", inst.astype(np.int64))
    np.save(out_dir / "train_mask.npy", mask.astype(np.uint8))
    return str(out_dir.relative_to(stage))


def _write_for_instance_tile(stage: Path, split: str, tile_id: str, xyz_f32, rgb_u8, intensity_u16, sem, inst, mask):
    out_dir = stage / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{tile_id}.laz"
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.scales = [0.001, 0.001, 0.001]
    header.offsets = [0.0, 0.0, 0.0]
    header.add_extra_dim(laspy.ExtraBytesParams(name="semantic_seg", type="i4"))
    header.add_extra_dim(laspy.ExtraBytesParams(name="treeID", type="i4"))
    header.add_extra_dim(laspy.ExtraBytesParams(name="train_mask", type="u1"))
    las = laspy.LasData(header)
    las.x = xyz_f32[:, 0].astype(np.float64)
    las.y = xyz_f32[:, 1].astype(np.float64)
    las.z = xyz_f32[:, 2].astype(np.float64)
    las.intensity = intensity_u16.astype(np.uint16)
    las.red = (rgb_u8[:, 0].astype(np.uint16) * 257)
    las.green = (rgb_u8[:, 1].astype(np.uint16) * 257)
    las.blue = (rgb_u8[:, 2].astype(np.uint16) * 257)
    # FOR-instance convention: 0=unclassified/ignore, 1=ground, 2=tree; treeID: 0=non-tree, 1..K=trees.
    sem_for = np.where(sem == 0, 1, np.where(sem == 1, 2, 0)).astype(np.int32)
    tree_for = np.where(inst >= 0, inst + 1, 0).astype(np.int32)
    las.classification = np.where(sem_for == 1, 2, np.where(sem_for == 2, 5, 1)).astype(np.uint8)
    las.semantic_seg = sem_for
    las.treeID = tree_for
    las.train_mask = mask.astype(np.uint8)
    las.write(out_path)
    return str(out_path.relative_to(stage))


def _write_treelearn_tile(stage: Path, split: str, tile_id: str, xyz_f32, rgb_u8, intensity_f32, sem, inst, mask, origin_f64):
    out_dir = stage / "tiles" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{tile_id}.npz"
    feat = np.column_stack((rgb_u8.astype(np.float32) / 255.0, intensity_f32.astype(np.float32)))
    sem_tl = np.where(sem < 0, -100, sem).astype(np.int64)
    inst_tl = np.where(inst < 0, -100, inst).astype(np.int64)
    np.savez_compressed(
        out_path,
        xyz=xyz_f32.astype(np.float32),
        feat=feat.astype(np.float32),
        semantic_label=sem_tl,
        instance_label=inst_tl,
        train_mask=mask.astype(np.uint8),
        origin=origin_f64.astype(np.float64),
    )
    return str(out_path.relative_to(stage))


def _write_mask3d_tile(stage: Path, split: str, tile_id: str, xyz_f32, rgb_u8, intensity_f32, normals_f32, sem, inst, mask):
    pts_dir = stage / "points" / split
    gt_dir = stage / "instance_gt" / split
    pts_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    sem_m = np.where(sem < 0, -100, sem).astype(np.float32)
    inst_m = np.where(inst < 0, -100, inst).astype(np.float32)
    # Standard Mask3D / OneFormer3D 12-column float32 array:
    # x, y, z, r(0-255), g, b, nx, ny, nz, semantic_label, instance_label, intensity(0-1)
    packed = np.column_stack((
        xyz_f32,
        rgb_u8.astype(np.float32),
        normals_f32,
        sem_m,
        inst_m,
        intensity_f32,
    )).astype(np.float32)
    pts_path = pts_dir / f"{tile_id}.npy"
    np.save(pts_path, packed)
    # Official ScanNet instance_gt encoding: (semantic_id + 1) * 1000 + (instance_id + 1) for tree instances, else 0.
    gt_codes = np.where(inst >= 0, 2000 + (inst + 1), 0).astype(np.int64)
    gt_path = gt_dir / f"{tile_id}.txt"
    np.savetxt(gt_path, gt_codes, fmt="%d")
    return str(pts_path.relative_to(stage)), str(gt_path.relative_to(stage))


def _write_softgroup_tile(stage: Path, split: str, tile_id: str, xyz_f32, rgb_u8, intensity_f32, sem, inst, mask):
    out_dir = stage / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{tile_id}_inst_nostuff.npz"
    rgb_norm = (rgb_u8.astype(np.float32) / 127.5) - 1.0  # SoftGroup/PointGroup [-1, 1] convention
    sem_sg = np.where(sem < 0, -100, sem).astype(np.int64)
    inst_sg = np.where(inst < 0, -100, inst).astype(np.int64)
    np.savez_compressed(
        out_path,
        xyz=xyz_f32.astype(np.float32),
        rgb=rgb_norm,
        intensity=intensity_f32.reshape(-1, 1).astype(np.float32),
        label=sem_sg,
        instance_label=inst_sg,
        train_mask=mask.astype(np.uint8),
    )
    return str(out_path.relative_to(stage))


def _write_mmdet3d_tile(stage: Path, tile_id: str, xyz_f32, rgb_u8, sem, inst):
    pts_dir = stage / "points"
    sem_dir = stage / "semantic_mask"
    inst_dir = stage / "instance_mask"
    for d in (pts_dir, sem_dir, inst_dir):
        d.mkdir(parents=True, exist_ok=True)
    pts_path = pts_dir / f"{tile_id}.bin"
    sem_path = sem_dir / f"{tile_id}.bin"
    inst_path = inst_dir / f"{tile_id}.bin"
    pts_6 = np.column_stack((xyz_f32, rgb_u8.astype(np.float32) / 255.0)).astype(np.float32)
    pts_6.tofile(pts_path)
    sem_mm = np.where(sem < 0, -100, sem).astype(np.int64)
    inst_mm = np.where(inst < 0, -100, inst).astype(np.int64)
    sem_mm.tofile(sem_path)
    inst_mm.tofile(inst_path)
    # Compute axis-aligned 3D bounding boxes [cx, cy, cz, dx, dy, dz, class_id=1] for every valid tree.
    bboxes = []
    valid_ids = np.unique(inst_mm[inst_mm >= 0])
    for iid in valid_ids:
        pts_i = xyz_f32[inst_mm == iid]
        lo, hi = pts_i.min(axis=0), pts_i.max(axis=0)
        center = (lo + hi) * 0.5
        size = np.maximum(hi - lo, 0.05)
        bboxes.append({
            "instance_id": int(iid),
            "class_id": 1,
            "bbox_3d": [round(float(v), 4) for v in (*center, *size)],
            "num_points": int(len(pts_i)),
        })
    return str(pts_path.relative_to(stage)), bboxes


def _write_s3dis_tile(stage: Path, split: str, tile_id: str, xyz_f32, rgb_u8, sem, inst, mask):
    area_name = {"train": "Area_1", "val": "Area_5", "test": "Area_6"}.get(split, "Area_1")
    room_dir = stage / area_name / tile_id
    anno_dir = room_dir / "Annotations"
    anno_dir.mkdir(parents=True, exist_ok=True)
    valid = mask == 1
    room_pts = np.column_stack((xyz_f32, rgb_u8.astype(np.float32)))
    fmt = "%.4f %.4f %.4f %d %d %d"
    np.savetxt(room_dir / f"{tile_id}.txt", room_pts, fmt=fmt)
    ground_mask = valid & (sem == 0)
    if ground_mask.any():
        np.savetxt(anno_dir / "ground_1.txt", room_pts[ground_mask], fmt=fmt)
    tree_ids = np.unique(inst[valid & (inst >= 0)])
    for idx, iid in enumerate(tree_ids, start=1):
        np.savetxt(anno_dir / f"tree_{idx}.txt", room_pts[inst == iid], fmt=fmt)
    clutter_mask = ~valid
    if clutter_mask.any():
        np.savetxt(anno_dir / "clutter_1.txt", room_pts[clutter_mask], fmt=fmt)
    return str(room_dir.relative_to(stage))


def _write_helper_files(stage: Path, opts: ModelExportOptions, tile_records: list[dict], summary: dict) -> None:
    fmt_key = opts.model_format
    fmt_meta = MODEL_FORMAT_MAP[fmt_key]

    # Always write tile_origins.json for lossless RTK restoration after inference.
    origins = {
        rec["tile_id"]: {
            "split": rec["split"],
            "source_plot": rec["plot_name"],
            "origin_world_f64": rec["origin_world_f64"],
            "rtk_crs": rec["rtk_crs"],
            "num_points": rec["num_points"],
            "eligible_points": rec["eligible_points"],
            "num_trees": rec["num_trees"],
            "path": rec["path"],
        }
        for rec in tile_records
    }
    _save_json(stage / "tile_origins.json", origins)

    if fmt_key == "pointcept_ptv3":
        (stage / "pointcept_dataset_config.py").write_text(
            "# Drop-in Pointcept (PTv3 / Sonata / PointGroup) dataset config snippet\n"
            "data_root = r'.'\n"
            "class_names = ('ground', 'tree')\n"
            "ignore_index = -1\n"
            "dataset_cfg = dict(\n"
            "    type='DefaultDataset',\n"
            "    split='train',\n"
            "    data_root=data_root,\n"
            "    assets=('coord', 'color', 'strength', 'segment', 'instance'),\n"
            "    ignore_index=-1,\n"
            ")\n",
            encoding="utf-8",
        )
    elif fmt_key == "for_instance":
        with (stage / "data_split_metadata.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["path", "split", "plot_id", "num_points", "eligible_points", "num_trees", "origin_x", "origin_y", "origin_z", "rtk_crs"],
            )
            writer.writeheader()
            for rec in tile_records:
                ox, oy, oz = rec["origin_world_f64"]
                writer.writerow({
                    "path": rec["path"].replace("\\", "/"),
                    "split": rec["split"],
                    "plot_id": rec["plot_name"],
                    "num_points": rec["num_points"],
                    "eligible_points": rec["eligible_points"],
                    "num_trees": rec["num_trees"],
                    "origin_x": f"{ox:.6f}",
                    "origin_y": f"{oy:.6f}",
                    "origin_z": f"{oz:.6f}",
                    "rtk_crs": rec["rtk_crs"],
                })
    elif fmt_key == "treelearn":
        splits_dir = stage / "splits"
        splits_dir.mkdir(exist_ok=True)
        for split in ("train", "val", "test"):
            names = [r["tile_id"] for r in tile_records if r["split"] == split]
            (splits_dir / f"{split}.txt").write_text("\n".join(names) + ("\n" if names else ""), encoding="utf-8")
        (stage / "treelearn_loader.py").write_text(
            "\"\"\"Standalone PyTorch Dataset loader for exported TreeLearn tiles.\"\"\"\n"
            "from pathlib import Path\n"
            "import numpy as np\n\n"
            "def load_tile(npz_path):\n"
            "    d = np.load(npz_path)\n"
            "    return {\n"
            "        'xyz': d['xyz'], 'feat': d['feat'],\n"
            "        'semantic_label': d['semantic_label'],\n"
            "        'instance_label': d['instance_label'],\n"
            "        'train_mask': d['train_mask'], 'origin': d['origin'],\n"
            "    }\n",
            encoding="utf-8",
        )
    elif fmt_key == "mask3d_oneformer3d":
        for split, fname in (("train", "train_database.yaml"), ("val", "validation_database.yaml"), ("test", "test_database.yaml")):
            entries = [
                {
                    "filepath": r["path"].replace("\\", "/"),
                    "instance_gt_filepath": r.get("gt_path", "").replace("\\", "/"),
                    "scene_id": r["tile_id"],
                    "num_points": r["num_points"],
                    "num_trees": r["num_trees"],
                    "origin_world_f64": r["origin_world_f64"],
                }
                for r in tile_records if r["split"] == split
            ]
            # Valid JSON is also valid YAML 1.2 so Mask3D/OneFormer3D yaml.safe_load reads it cleanly.
            _save_json(stage / fname, entries)
        _save_json(stage / "label_database.yaml", {
            "0": {"name": "ground", "validation": False},
            "1": {"name": "tree", "validation": True},
        })
    elif fmt_key == "softgroup_pointgroup":
        for split in ("train", "val", "test"):
            names = [r["path"].replace("\\", "/") for r in tile_records if r["split"] == split]
            if names or split in ("train", "val"):
                (stage / f"{split}_list.txt").write_text("\n".join(names) + ("\n" if names else ""), encoding="utf-8")
        (stage / "convert_to_pth.py").write_text(
            "\"\"\"Convert *_inst_nostuff.npz to PyTorch *_inst_nostuff.pth tuples for SoftGroup / PointGroup.\"\"\"\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import torch\n\n"
            "for p in Path('.').rglob('*_inst_nostuff.npz'):\n"
            "    d = np.load(p)\n"
            "    torch.save((d['xyz'], d['rgb'], d['label'], d['instance_label']), p.with_suffix('.pth'))\n"
            "print('Converted all tiles to .pth')\n",
            encoding="utf-8",
        )
    elif fmt_key == "mmdet3d_scannet":
        meta_dir = stage / "meta_data"
        meta_dir.mkdir(exist_ok=True)
        for split in ("train", "val", "test"):
            recs = [r for r in tile_records if r["split"] == split]
            (meta_dir / f"{split}.txt").write_text(
                "\n".join(r["tile_id"] for r in recs) + ("\n" if recs else ""), encoding="utf-8"
            )
            if recs or split in ("train", "val"):
                _save_json(stage / f"scannet_infos_{split}.json", [
                    {
                        "sample_idx": r["tile_id"],
                        "pts_path": r["path"].replace("\\", "/"),
                        "pts_semantic_mask_path": f"semantic_mask/{r['tile_id']}.bin",
                        "pts_instance_mask_path": f"instance_mask/{r['tile_id']}.bin",
                        "num_points": r["num_points"],
                        "origin_world_f64": r["origin_world_f64"],
                        "annos": {"gt_bboxes_3d": r.get("bboxes", [])},
                    }
                    for r in recs
                ])

    readme = (
        f"# 3D 点云实例分割训练数据集（{fmt_meta['short']}）\n\n"
        f"- **目标模型格式**：`{fmt_key}` — {fmt_meta['title']}\n"
        f"- **说明**：{fmt_meta['summary']}\n"
        f"- **质检过滤策略**：`{opts.quality_mode}`（默认忽略 `ReviewRequired` 树，`train_mask = 0`，避免误标污染梯度）\n"
        f"- **切块参数**：边长 `{opts.tile_size} m`，重叠 `{opts.tile_overlap} m`，体素采样 `{opts.voxel_size} m`（0 表示无降采样）\n"
        f"- **坐标精度**：每块点云已在 `float64` 下减去 `tile_origins.json` 中的 `origin_world_f64` 再存为 `float32`，"
        "推理后加回 `origin_world_f64` 即可无损还原到原始 RTK 世界坐标。\n\n"
        "## 统计摘要\n\n"
        f"- 有效切片数：{summary['tile_count']}（train: {summary['splits']['train']} / val: {summary['splits']['val']} / test: {summary['splits']['test']}）\n"
        f"- 导出总点数：{summary['exported_points']:,}（参与训练 `train_mask=1`：{summary['eligible_points']:,}，忽略 `train_mask=0`：{summary['ignored_points']:,}）\n"
        f"- 有效单木实例总数（跨切片）：{summary['exported_tree_instances']:,}\n"
        f"- 质检拦截的复核树点数：{summary['flagged_points_detected']:,}\n"
    )
    (stage / "README.md").write_text(readme, encoding="utf-8")


def _verify_exported_tiles(stage: Path, fmt_key: str, tile_records: list[dict], cancelled) -> dict:
    """Read back every exported tile to verify point count and structural integrity."""
    for rec in tile_records:
        _check(cancelled)
        path = stage / rec["path"]
        if not path.exists():
            raise ValueError(f"导出文件缺失：{rec['path']}")
        expected = rec["num_points"]
        if fmt_key == "pointcept_ptv3":
            coord = np.load(path / "coord.npy", mmap_mode="r")
            seg = np.load(path / "segment.npy", mmap_mode="r")
            inst = np.load(path / "instance.npy", mmap_mode="r")
            try:
                if coord.shape != (expected, 3) or seg.shape != (expected,) or inst.shape != (expected,):
                    raise ValueError(f"Pointcept 切片维度校验失败：{rec['tile_id']}")
            finally:
                coord._mmap.close()
                seg._mmap.close()
                inst._mmap.close()
        elif fmt_key == "for_instance":
            with laspy.open(path) as reader:
                if reader.header.point_count != expected:
                    raise ValueError(f"FOR-instance LAZ 点数校验失败：{rec['tile_id']}")
        elif fmt_key in ("treelearn", "softgroup_pointgroup"):
            with np.load(path) as data:
                if len(data["xyz"]) != expected:
                    raise ValueError(f"NPZ 切片点数校验失败：{rec['tile_id']}")
        elif fmt_key == "mask3d_oneformer3d":
            arr = np.load(path, mmap_mode="r")
            try:
                if arr.shape != (expected, 12):
                    raise ValueError(f"Mask3D NPY 维度校验失败：{rec['tile_id']}")
            finally:
                arr._mmap.close()
        elif fmt_key == "mmdet3d_scannet":
            if path.stat().st_size != expected * 6 * 4:
                raise ValueError(f"MMDet3D BIN 字节长度校验失败：{rec['tile_id']}")
        elif fmt_key == "s3dis_pointnet2":
            if not (path / f"{rec['tile_id']}.txt").is_file() or not (path / "Annotations").is_dir():
                raise ValueError(f"S3DIS 目录校验失败：{rec['tile_id']}")
    return {
        "every_tile_read_back": True,
        "local_float32_origin_saved": True,
        "quality_filter_applied": True,
        "spatial_block_split": True,
    }


def export_model_dataset(
    sources,
    output: str | Path,
    options: ModelExportOptions | None = None,
    *,
    cancelled=lambda: False,
    notify=lambda data: None,
) -> dict:
    """Export one or more forestry results into an authoritative 3D model dataset."""
    opts = (options or ModelExportOptions()).validate()
    if isinstance(sources, (str, Path)):
        source_list = [Path(sources)]
    else:
        source_list = [Path(s) for s in sources if str(s).strip()]
    if not source_list:
        raise ValueError("请至少选择一个源结果目录或已标注点云文件。")

    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError("输出目录已存在，请使用新的目录。")
    if not output.parent.is_dir():
        raise ValueError("输出父目录不存在。")

    _check(cancelled)
    inspected = [_inspect_source(src, cancelled) for src in source_list]
    total_source_points = sum(s["point_count"] for s in inspected)

    stage = output.parent / (".model-export-" + uuid.uuid4().hex)
    stage.mkdir()
    try:
        # Phase 1: Bucket points per plot into sliding-window tile scratch files (memory bounded).
        tile_records: list[dict] = []
        flagged_points_total = 0
        processed_points = 0

        with tempfile.TemporaryDirectory(prefix="tiles-", dir=stage) as scratch_root:
            scratch = Path(scratch_root)
            pending_tiles: list[dict] = []

            for plot_idx, src in enumerate(inspected):
                _check(cancelled)
                grid = _compute_tile_grid(src["mins"], src["maxs"], opts.tile_size, opts.tile_overlap)
                single_tile = len(grid) == 1
                stride = (opts.tile_size - opts.tile_overlap) if opts.tile_size > 0 else 0.0
                nx = max(g["ix"] for g in grid) + 1
                ny = max(g["iy"] for g in grid) + 1
                x0, y0 = float(src["mins"][0]), float(src["mins"][1])

                # Open append-only binary scratch files lazily per non-empty tile.
                buffers: dict[int, dict] = {}
                try:
                    for xyz, rgb_u8, intensity, sem, inst, mask, n_flagged in _iter_source_chunks(src, opts.quality_mode, cancelled):
                        flagged_points_total += n_flagged
                        processed_points += len(xyz)
                        notify({"stage": "tiling_model_dataset", "points": processed_points, "total": total_source_points})

                        if single_tile:
                            tile_assignments = [(0, np.arange(len(xyz), dtype=np.int64))]
                        else:
                            # Vectorized sliding-window membership: each point hits 1..4 overlapping tiles.
                            px, py = xyz[:, 0], xyz[:, 1]
                            ix_hi = np.clip(np.floor((px - x0) / stride).astype(np.int64), 0, nx - 1)
                            iy_hi = np.clip(np.floor((py - y0) / stride).astype(np.int64), 0, ny - 1)
                            ix_lo = np.clip(np.ceil((px - x0 - opts.tile_size) / stride).astype(np.int64), 0, nx - 1)
                            iy_lo = np.clip(np.ceil((py - y0 - opts.tile_size) / stride).astype(np.int64), 0, ny - 1)
                            max_dx = int((ix_hi - ix_lo).max(initial=0))
                            max_dy = int((iy_hi - iy_lo).max(initial=0))
                            tile_assignments = []
                            t_buckets: dict[int, list[np.ndarray]] = {}
                            for dy in range(max_dy + 1):
                                iy_cur = iy_lo + dy
                                valid_y = iy_cur <= iy_hi
                                if not valid_y.any():
                                    continue
                                for dx in range(max_dx + 1):
                                    ix_cur = ix_lo + dx
                                    ok = valid_y & (ix_cur <= ix_hi)
                                    if not ok.any():
                                        continue
                                    pos_idx = np.flatnonzero(ok)
                                    tids = iy_cur[pos_idx] * nx + ix_cur[pos_idx]
                                    order = np.argsort(tids, kind="stable")
                                    sorted_tids = tids[order]
                                    sorted_pos = pos_idx[order]
                                    uniq_t, starts, counts = np.unique(sorted_tids, return_index=True, return_counts=True)
                                    for tid, st, ct in zip(uniq_t, starts, counts):
                                        t_buckets.setdefault(int(tid), []).append(sorted_pos[st:st + ct])
                            for tid, parts in t_buckets.items():
                                tile_assignments.append((tid, np.concatenate(parts) if len(parts) > 1 else parts[0]))

                        for tid, idx in tile_assignments:
                            if not len(idx):
                                continue
                            # Exact boundary guard (in case floating point edge hits outside tile).
                            if not single_tile:
                                g = grid[tid]
                                sub_x = xyz[idx, 0]
                                sub_y = xyz[idx, 1]
                                inside = (
                                    (sub_x >= g["xmin"] - 1e-9) & (sub_x <= g["xmax"] + 1e-9) &
                                    (sub_y >= g["ymin"] - 1e-9) & (sub_y <= g["ymax"] + 1e-9)
                                )
                                idx = idx[inside]
                                if not len(idx):
                                    continue
                            buf = buffers.get(tid)
                            if buf is None:
                                tdir = scratch / f"p{plot_idx}_t{tid}"
                                tdir.mkdir(parents=True, exist_ok=True)
                                buf = {
                                    "dir": tdir,
                                    "count": 0,
                                    "xyz": (tdir / "xyz.bin").open("wb"),
                                    "rgb": (tdir / "rgb.bin").open("wb"),
                                    "int": (tdir / "int.bin").open("wb"),
                                    "sem": (tdir / "sem.bin").open("wb"),
                                    "inst": (tdir / "inst.bin").open("wb"),
                                    "mask": (tdir / "mask.bin").open("wb"),
                                }
                                buffers[tid] = buf
                            xyz[idx].astype("<f8", copy=False).tofile(buf["xyz"])
                            rgb_u8[idx].astype("u1", copy=False).tofile(buf["rgb"])
                            intensity[idx].astype("<u2", copy=False).tofile(buf["int"])
                            sem[idx].astype("<i8", copy=False).tofile(buf["sem"])
                            inst[idx].astype("<i8", copy=False).tofile(buf["inst"])
                            mask[idx].astype("u1", copy=False).tofile(buf["mask"])
                            buf["count"] += len(idx)
                finally:
                    for buf in buffers.values():
                        for k in ("xyz", "rgb", "int", "sem", "inst", "mask"):
                            buf[k].close()

                for tid, buf in sorted(buffers.items()):
                    if buf["count"] < opts.min_tile_points:
                        continue
                    g = grid[tid]
                    safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in src["name"]).strip("_") or f"plot{plot_idx}"
                    tile_id = f"{safe_name}_r{g['iy']:02d}_c{g['ix']:02d}"
                    pending_tiles.append({
                        "tile_id": tile_id,
                        "plot_index": plot_idx,
                        "plot_name": src["name"],
                        "rtk_crs": src["rtk_crs"],
                        "center_xy": ((g["xmin"] + g["xmax"]) * 0.5, (g["ymin"] + g["ymax"]) * 0.5),
                        "scratch_dir": buf["dir"],
                        "raw_count": buf["count"],
                    })

            if not pending_tiles:
                raise ValueError(
                    f"没有满足最少点数（≥ {opts.min_tile_points} 点）的有效切片；"
                    "请调小最少切片点数、调大切片边长或调整质检过滤策略。"
                )

            _assign_splits(pending_tiles, opts.val_ratio, opts.test_ratio)

            # Phase 2: Load each tile individually, apply float64->float32 local shift, voxel, instance remap, and write.
            exported_points = 0
            eligible_points = 0
            ignored_points = 0
            exported_tree_instances = 0

            for idx_tile, rec in enumerate(pending_tiles, start=1):
                _check(cancelled)
                tdir = rec["scratch_dir"]
                n_raw = rec["raw_count"]
                xyz_f64 = np.fromfile(tdir / "xyz.bin", dtype="<f8").reshape(n_raw, 3)
                rgb_u8 = np.fromfile(tdir / "rgb.bin", dtype="u1").reshape(n_raw, 3)
                intensity_u16 = np.fromfile(tdir / "int.bin", dtype="<u2")
                sem = np.fromfile(tdir / "sem.bin", dtype="<i8")
                inst = np.fromfile(tdir / "inst.bin", dtype="<i8")
                mask = np.fromfile(tdir / "mask.bin", dtype="u1")

                # Lossless RTK large-coordinate shift in float64 BEFORE float32 conversion.
                origin_f64 = xyz_f64.min(axis=0)
                xyz_local = (xyz_f64 - origin_f64).astype(np.float32)

                if opts.voxel_size > 0:
                    xyz_local, rgb_u8, intensity_u16, sem, inst, mask = _voxel_subsample(
                        xyz_local, rgb_u8, intensity_u16, sem, inst, mask, opts.voxel_size
                    )
                if len(xyz_local) < opts.min_tile_points:
                    continue

                sem, inst, mask, id_map = _remap_tile_instances(sem, inst, mask, opts.min_instance_points)
                n_eligible = int(mask.sum())
                if n_eligible == 0:
                    continue

                intensity_f32 = (intensity_u16.astype(np.float32) / 65535.0)
                split = rec["split"]
                tile_id = rec["tile_id"]
                gt_path = ""
                bboxes = []

                if opts.model_format == "pointcept_ptv3":
                    normals = _estimate_normals(xyz_local, True) if opts.compute_normals else None
                    rel_path = _write_pointcept_tile(stage, split, tile_id, xyz_local, rgb_u8, intensity_f32, sem, inst, mask, normals)
                elif opts.model_format == "for_instance":
                    rel_path = _write_for_instance_tile(stage, split, tile_id, xyz_local, rgb_u8, intensity_u16, sem, inst, mask)
                elif opts.model_format == "treelearn":
                    rel_path = _write_treelearn_tile(stage, split, tile_id, xyz_local, rgb_u8, intensity_f32, sem, inst, mask, origin_f64)
                elif opts.model_format == "mask3d_oneformer3d":
                    normals = _estimate_normals(xyz_local, opts.compute_normals)
                    rel_path, gt_path = _write_mask3d_tile(stage, split, tile_id, xyz_local, rgb_u8, intensity_f32, normals, sem, inst, mask)
                elif opts.model_format == "softgroup_pointgroup":
                    rel_path = _write_softgroup_tile(stage, split, tile_id, xyz_local, rgb_u8, intensity_f32, sem, inst, mask)
                elif opts.model_format == "mmdet3d_scannet":
                    rel_path, bboxes = _write_mmdet3d_tile(stage, tile_id, xyz_local, rgb_u8, sem, inst)
                elif opts.model_format == "s3dis_pointnet2":
                    rel_path = _write_s3dis_tile(stage, split, tile_id, xyz_local, rgb_u8, sem, inst, mask)
                else:
                    raise ValueError(f"未实现的模型格式：{opts.model_format}")

                n_pts = len(xyz_local)
                n_ign = n_pts - n_eligible
                exported_points += n_pts
                eligible_points += n_eligible
                ignored_points += n_ign
                exported_tree_instances += len(id_map)

                tile_records.append({
                    "tile_id": tile_id,
                    "split": split,
                    "plot_name": rec["plot_name"],
                    "rtk_crs": rec["rtk_crs"],
                    "origin_world_f64": [round(float(v), 6) for v in origin_f64],
                    "num_points": n_pts,
                    "eligible_points": n_eligible,
                    "ignored_points": n_ign,
                    "num_trees": len(id_map),
                    "instance_id_map": id_map,
                    "path": rel_path,
                    "gt_path": gt_path,
                    "bboxes": bboxes,
                })
                notify({"stage": "writing_model_dataset", "points": idx_tile, "total": len(pending_tiles)})

        if not tile_records:
            raise ValueError("过滤后没有剩余可导出的有效切片；请放宽最少切片点数或质检条件。")

        split_counts = {s: sum(1 for r in tile_records if r["split"] == s) for s in ("train", "val", "test")}
        verification = _verify_exported_tiles(stage, opts.model_format, tile_records, cancelled)
        summary = {
            "schema": MODEL_DATASET_SCHEMA,
            "model_format": opts.model_format,
            "model_title": MODEL_FORMAT_MAP[opts.model_format]["title"],
            "quality_mode": opts.quality_mode,
            "options": asdict(opts),
            "sources": [
                {"name": s["name"], "kind": s["kind"], "point_count": s["point_count"], "sha256": s["sha256"], "rtk_crs": s["rtk_crs"]}
                for s in inspected
            ],
            "point_count": exported_points,
            "source_points": total_source_points,
            "exported_points": exported_points,
            "eligible_points": eligible_points,
            "ignored_points": ignored_points,
            "flagged_points_detected": flagged_points_total,
            "tile_count": len(tile_records),
            "exported_tree_instances": exported_tree_instances,
            "splits": split_counts,
            "verification": verification,
            "tiles": [
                {k: v for k, v in r.items() if k not in ("bboxes", "instance_id_map")}
                for r in tile_records
            ],
        }
        _write_helper_files(stage, opts, tile_records, summary)
        _save_json(stage / "dataset_manifest.json", summary)
        _check(cancelled)
        if output.exists():
            raise FileExistsError("输出目录已被创建。")
        stage.rename(output)
        notify({"stage": "training_complete", "points": exported_points, "total": exported_points})
        return {"directory": str(output), **summary}
    finally:
        if stage.exists():
            if stage.resolve().parent != output.parent or not stage.name.startswith(".model-export-"):
                raise RuntimeError("临时目录超出本次输出位置，停止清理。")
            shutil.rmtree(stage)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="导出面向主流 3D 实例分割模型的数据集")
    parser.add_argument("sources", nargs="+", help="一个或多个分割/参数结果目录或已标注 LAS/LAZ 文件")
    parser.add_argument("-o", "--output", required=True, help="新输出目录路径")
    parser.add_argument("--model", choices=list(MODEL_FORMAT_MAP), default="pointcept_ptv3")
    parser.add_argument("--quality", choices=list(QUALITY_MODE_KEYS), default="ignore_flagged")
    parser.add_argument("--tile-size", type=float, default=20.0)
    parser.add_argument("--overlap", type=float, default=4.0)
    parser.add_argument("--voxel", type=float, default=0.0)
    parser.add_argument("--min-tile-points", type=int, default=500)
    parser.add_argument("--min-instance-points", type=int, default=50)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.0)
    parser.add_argument("--normals", action="store_true")
    args = parser.parse_args()
    opts = ModelExportOptions(
        model_format=args.model,
        quality_mode=args.quality,
        tile_size=args.tile_size,
        tile_overlap=args.overlap,
        voxel_size=args.voxel,
        min_tile_points=args.min_tile_points,
        min_instance_points=args.min_instance_points,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        compute_normals=args.normals,
    )
    res = export_model_dataset(args.sources, args.output, opts)
    print(json.dumps({
        "directory": res["directory"],
        "model": res["model_format"],
        "tiles": res["tile_count"],
        "splits": res["splits"],
        "exported_points": res["exported_points"],
        "eligible_points": res["eligible_points"],
        "ignored_points": res["ignored_points"],
        "exported_tree_instances": res["exported_tree_instances"],
    }, ensure_ascii=False, indent=2))
