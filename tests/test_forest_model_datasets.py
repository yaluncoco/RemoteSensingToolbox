"""Unit tests for authoritative 3D instance-segmentation model dataset exporters."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import laspy
import numpy as np
from PyQt5.QtWidgets import QApplication

from PointCloud.forest_metrics_workflow import run_metrics
from PointCloud.forest_model_datasets import (
    MODEL_FORMATS,
    ModelExportOptions,
    export_model_dataset,
)
from PointCloud.forestry_training import export_training
from PointCloud.forestry_training_gui import TrainingWindow
from Toolbox.metrics_self_test import synthetic_inventory
from Toolbox.training_self_test import training_fixture

app = QApplication.instance() or QApplication([])


def _large_plot_metrics_fixture(root: Path):
    """Build a synthetic 45 m x 25 m plot with 3 clean trees + 1 flagged ReviewRequired tree."""
    rng = np.random.default_rng(2026)
    gx, gy = np.meshgrid(np.arange(0.0, 45.0, 0.5), np.arange(0.0, 25.0, 0.5))
    ground = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(gx.size)))
    clouds = [ground]
    labels = [np.zeros(len(ground), dtype="i8")]
    classes = [np.full(len(ground), 2, dtype="u1")]

    # Tree 10, 20, 30: complete 360-deg trunks -> pass DBH & quality checks.
    # Tree 40: partial 60-deg trunk arc -> triggers ReviewRequired (dbh_partial_arc).
    specs = [
        (10, 6.0, 8.0, 0.16, 2 * np.pi),
        (20, 22.0, 12.0, 0.22, 2 * np.pi),
        (30, 38.0, 16.0, 0.18, 2 * np.pi),
        (40, 12.0, 18.0, 0.20, np.pi / 3.0),
    ]
    for tid, cx, cy, rad, arc in specs:
        ang = np.tile(np.linspace(0, arc, 40, endpoint=False), 30)
        z = np.repeat(np.linspace(0.35, 3.0, 30), 40)
        trunk = np.column_stack((cx + rad * np.cos(ang), cy + rad * np.sin(ang), z))
        ca = rng.uniform(0, 2 * np.pi, 1800)
        cr = rng.uniform(0.2, 1.3, 1800)
        crown = np.column_stack((cx + cr * np.cos(ca), cy + cr * np.sin(ca), rng.uniform(3.0, 9.0, 1800)))
        pts = np.concatenate((trunk, crown))
        clouds.append(pts)
        labels.append(np.full(len(pts), tid, dtype="i8"))
        classes.append(np.zeros(len(pts), dtype="u1"))

    xyz = np.concatenate(clouds)
    header = laspy.LasHeader(point_format=3, version="1.4")
    header.offsets = [432335.0, 4446146.0, 35.0]
    header.scales = [0.001, 0.001, 0.001]
    header.add_extra_dim(laspy.ExtraBytesParams(name="TreeID", type="i8"))
    from rasterio.crs import CRS
    header.vlrs.append(laspy.vlrs.known.WktCoordinateSystemVlr(CRS.from_epsg(4509).to_wkt()))
    header.global_encoding.wkt = True
    las = laspy.LasData(header)
    las.x, las.y, las.z = (xyz + header.offsets).T
    las.classification = np.concatenate(classes)
    las.intensity = rng.integers(10, 5000, size=len(xyz), dtype="u2")
    las.red = rng.integers(0, 65535, size=len(xyz), dtype="u2")
    las.green = rng.integers(0, 65535, size=len(xyz), dtype="u2")
    las.blue = rng.integers(0, 65535, size=len(xyz), dtype="u2")
    las.TreeID = np.concatenate(labels)
    src_path = root / "plot_rtk.laz"
    las.write(src_path)
    res = run_metrics(src_path, root, coordinates_in_metres=True)
    return Path(res["output_directory"])


class ModelDatasetExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.metrics_dir = _large_plot_metrics_fixture(cls.root)
        cls.seg_dir, _ = training_fixture(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all_seven_authoritative_model_formats_export_and_verify(self):
        for spec in MODEL_FORMATS:
            key = spec["key"]
            with self.subTest(model=key):
                out_dir = self.root / f"export_{key}"
                opts = ModelExportOptions(
                    model_format=key,
                    quality_mode="ignore_flagged",
                    tile_size=22.0,
                    tile_overlap=4.0,
                    min_tile_points=100,
                    min_instance_points=30,
                    val_ratio=0.25,
                )
                res = export_model_dataset(self.metrics_dir, out_dir, opts)
                self.assertEqual(res["model_format"], key)
                self.assertGreaterEqual(res["tile_count"], 2)
                self.assertGreater(res["splits"]["train"], 0)
                self.assertGreater(res["splits"]["val"], 0)
                self.assertTrue(all(res["verification"].values()))
                self.assertTrue((out_dir / "dataset_manifest.json").is_file())
                self.assertTrue((out_dir / "tile_origins.json").is_file())
                self.assertTrue((out_dir / "README.md").is_file())

                origins = json.loads((out_dir / "tile_origins.json").read_text(encoding="utf-8"))
                first_origin = next(iter(origins.values()))
                self.assertGreater(first_origin["origin_world_f64"][0], 432000.0)
                self.assertEqual(first_origin["rtk_crs"], "EPSG:4509")

                # Format-specific structural assertions
                if key == "pointcept_ptv3":
                    self.assertTrue((out_dir / "pointcept_dataset_config.py").is_file())
                    tile_dir = out_dir / first_origin["path"]
                    coord = np.load(tile_dir / "coord.npy")
                    self.assertEqual(coord.dtype, np.float32)
                    self.assertLess(float(coord[:, 0].max()), 30.0)
                    mask = np.load(tile_dir / "train_mask.npy")
                    self.assertEqual(len(mask), len(coord))
                elif key == "for_instance":
                    self.assertTrue((out_dir / "data_split_metadata.csv").is_file())
                    with laspy.open(out_dir / first_origin["path"]) as r:
                        dims = set(r.header.point_format.dimension_names)
                        self.assertTrue({"semantic_seg", "treeID", "train_mask"}.issubset(dims))
                elif key == "treelearn":
                    self.assertTrue((out_dir / "splits" / "train.txt").is_file())
                    with np.load(out_dir / first_origin["path"]) as d:
                        self.assertTrue({"xyz", "feat", "semantic_label", "instance_label", "train_mask", "origin"}.issubset(d.files))
                elif key == "mask3d_oneformer3d":
                    self.assertTrue((out_dir / "train_database.yaml").is_file())
                    self.assertTrue((out_dir / "label_database.yaml").is_file())
                    arr = np.load(out_dir / first_origin["path"])
                    self.assertEqual(arr.shape[1], 12)
                elif key == "softgroup_pointgroup":
                    self.assertTrue((out_dir / "convert_to_pth.py").is_file())
                    with np.load(out_dir / first_origin["path"]) as d:
                        self.assertGreaterEqual(float(d["rgb"].min()), -1.01)
                        self.assertLessEqual(float(d["rgb"].max()), 1.01)
                elif key == "mmdet3d_scannet":
                    self.assertTrue((out_dir / "scannet_infos_train.json").is_file())
                    infos = json.loads((out_dir / "scannet_infos_train.json").read_text(encoding="utf-8"))
                    self.assertGreater(len(infos), 0)
                elif key == "s3dis_pointnet2":
                    self.assertTrue((out_dir / "Area_1").is_dir())
                    self.assertTrue((out_dir / "Area_5").is_dir())

    def test_quality_filter_modes_handle_review_required_trees_correctly(self):
        # Verify tree 40 was indeed flagged as ReviewRequired in metrics CSV.
        with (self.metrics_dir / "林业参数.csv").open(encoding="utf-8-sig") as f:
            by_id = {int(r["TreeID"]): r for r in csv.DictReader(f)}
        self.assertEqual(by_id[40]["ReviewRequired"], "True")
        self.assertEqual(by_id[10]["ReviewRequired"], "False")

        base = dict(model_format="pointcept_ptv3", tile_size=0.0, min_tile_points=10, min_instance_points=20, val_ratio=0.0)
        res_ignore = export_model_dataset(self.metrics_dir, self.root / "qc_ignore", ModelExportOptions(quality_mode="ignore_flagged", **base))
        res_drop = export_model_dataset(self.metrics_dir, self.root / "qc_drop", ModelExportOptions(quality_mode="drop_flagged", **base))
        res_seg_only = export_model_dataset(self.metrics_dir, self.root / "qc_seg_only", ModelExportOptions(quality_mode="ignore_seg_only", **base))
        res_all = export_model_dataset(self.metrics_dir, self.root / "qc_all", ModelExportOptions(quality_mode="keep_all", **base))

        # ignore_flagged: keeps all geometry points, sets ReviewRequired tree 40 points to train_mask=0, only 3 valid trees.
        self.assertEqual(res_ignore["exported_tree_instances"], 3)
        self.assertEqual(res_ignore["exported_points"], res_all["exported_points"])
        self.assertGreater(res_ignore["ignored_points"], 2500)

        # drop_flagged: physically drops tree 40 points, keeping 3 clean trees + ground with zero ignored points.
        self.assertEqual(res_drop["exported_tree_instances"], 3)
        self.assertLess(res_drop["exported_points"], res_ignore["exported_points"])
        self.assertEqual(res_drop["ignored_points"], 0)

        # ignore_seg_only: tree 40 only failed DBH arc (not segmentation/ground), so all 4 trees remain active.
        self.assertEqual(res_seg_only["exported_tree_instances"], 4)
        self.assertEqual(res_all["exported_tree_instances"], 4)

    def test_voxel_subsampling_and_segmentation_job_and_multi_source_export(self):
        out_dir = self.root / "multi_source"
        opts = ModelExportOptions(
            model_format="pointcept_ptv3",
            quality_mode="ignore_flagged",
            tile_size=0.0,
            voxel_size=0.1,
            min_tile_points=2,
            min_instance_points=2,
            val_ratio=0.5,
        )
        res = export_training([self.seg_dir, self.metrics_dir], out_dir, "pointcept_ptv3", model_options=opts)
        self.assertEqual(len(res["sources"]), 2)
        self.assertEqual(res["tile_count"], 2)
        self.assertLess(res["exported_points"], res["source_points"])

    def test_gui_exposes_model_formats_and_quality_options(self):
        window = TrainingWindow()
        self.addCleanup(window.close)
        keys = [window.format.itemData(i) for i in range(window.format.count())]
        for spec in MODEL_FORMATS:
            self.assertIn(spec["key"], keys)
        for raw_key in ("txt", "numpy", "both"):
            self.assertIn(raw_key, keys)
        self.assertEqual(window.quality_mode.currentData(), "ignore_flagged")
        self.assertTrue(window.model_group.isEnabled())
        window.format.setCurrentIndex(window.format.findData("txt"))
        self.assertFalse(window.model_group.isEnabled())


if __name__ == "__main__":
    unittest.main()
