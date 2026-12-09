import json
import os
from pathlib import Path
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import laspy
import numpy as np
from PyQt5.QtCore import QSettings, Qt, QPoint
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from PointCloud.forest_metrics_workflow import run_metrics
from PointCloud.forest_scene import load_scene, export_instances
from PointCloud.forest_metrics_gui import ForestMetricsWindow
from PointCloud.forest_viewer import ForestCanvas
from PointCloud.forestry_io import fingerprint
from Toolbox.metrics_self_test import synthetic_inventory

app = QApplication.instance() or QApplication([])


def wait_for(window):
    end = time.monotonic() + 30
    while window.scene_worker is not None:
        app.processEvents()
        QTest.qWait(5)
        if time.monotonic() > end:
            raise TimeoutError("Scene worker did not finish")
    app.processEvents()


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.source = synthetic_inventory(cls.root)
        cls.original_hash = fingerprint(cls.source)
        cls.result = run_metrics(cls.source, cls.root, coordinates_in_metres=True)
        cls.output = Path(cls.result["output_directory"])
        cls.scene = load_scene(cls.output)

    @classmethod
    def tearDownClass(cls):
        app.processEvents()
        cls.temp.cleanup()

    def test_bounded_preview_keeps_nonconsecutive_ids_and_rtk_fields(self):
        self.assertEqual(set(np.unique(self.scene["ids"])), {0, 7, 100003})
        self.assertLessEqual(len(self.scene["ids"]), 200_000)
        self.assertLess(len(self.scene["ids"]), self.result["summary"]["source_points"])
        self.assertEqual(len(self.scene["rows"][0]), 33)
        self.assertEqual(self.scene["rows"][0]["RTK_CRS"], "EPSG:32650")
        self.assertTrue(116.0 < float(self.scene["rows"][0]["Longitude_deg"]) < 116.5)
        self.assertTrue(40.0 < float(self.scene["rows"][0]["Latitude_deg"]) < 40.5)
        self.assertAlmostEqual(float(self.scene["rows"][0]["Z_Base_m"]), 90.0, delta=.5)
        self.assertEqual(fingerprint(self.source), self.original_hash)

    def test_full_instance_exports_preserve_original_records_and_metadata(self):
        result = export_instances(self.scene, [100003, 7], self.root)
        original = laspy.read(self.output / "参数标注.laz")
        for path in result["files"]:
            target = laspy.read(path)
            tree_id = int(Path(path).stem.split("_")[1])
            expected = original[original.metric_tree_id == tree_id]
            self.assertEqual(target.points.array.tobytes(), expected.points.array.tobytes())
            np.testing.assert_array_equal(target.header.scales, original.header.scales)
            np.testing.assert_array_equal(target.header.offsets, original.header.offsets)
            vlrs = lambda h: [(v.user_id, v.record_id, v.record_data_bytes()) for v in h.vlrs
                             if v.user_id != "laszip encoded" and not (v.user_id == "LASF_Spec" and v.record_id == 4)]
            self.assertEqual(vlrs(target.header), vlrs(original.header))
            self.assertEqual(target.header.evlrs[0].record_data, original.header.evlrs[0].record_data)
        self.assertTrue(result["original_records_verified"])
        self.assertEqual(fingerprint(self.source), self.original_hash)

    def test_export_without_full_annotated_cloud_retains_original_dimensions(self):
        result = run_metrics(self.source, self.root, coordinates_in_metres=True, export_cloud=False)
        scene = load_scene(result["output_directory"])
        exported = export_instances(scene, [7], self.root)
        original = laspy.read(self.source)
        target = laspy.read(exported["files"][0])
        expected = original[original.TreeID == 7]
        for name in original.points.array.dtype.names:
            self.assertEqual(target.points.array[name].tobytes(), expected.points.array[name].tobytes())
        self.assertTrue(np.all(target.metric_tree_id == 7))

    def test_old_results_open_without_recomputing_measurements(self):
        path = self.output / "scene.json"
        data = path.read_bytes()
        path.unlink()
        try:
            scene = load_scene(self.output)
            self.assertEqual(scene["manifest"]["schema"], 0)
            self.assertEqual(set(np.unique(scene["ids"])), {0, 7, 100003})
            self.assertEqual(scene["rows"], self.scene["rows"])
        finally:
            path.write_bytes(data)

    def test_changed_label_index_is_rejected(self):
        path = self.output / "instance_labels.npy"
        content = path.read_bytes()
        path.write_bytes(content + b"changed")
        try:
            with self.assertRaisesRegex(ValueError, "编号索引校验失败"):
                export_instances(self.scene, [7], self.root)
        finally:
            path.write_bytes(content)

    def test_cancelled_export_creates_no_completed_result(self):
        from PointCloud.cloudcompare import SegmentationCancelled
        with self.assertRaises(SegmentationCancelled):
            export_instances(self.scene, [7], self.root, cancelled=lambda: True)

    def test_canvas_depth_picking_and_orientation(self):
        canvas = ForestCanvas()
        canvas.resize(600, 450)
        scene = dict(self.scene, xyz=np.array([[0., 1., 0.], [0., 2., 0.], [0., 0., 1.]]),
                     ids=np.array([7, 100003, 7]), height=np.array([0., 0., 1.]), rgb=np.zeros((3, 3), dtype="u1"))
        canvas.set_scene(scene)
        canvas.show_labels = False
        canvas.reset_view("front")
        projected, _, _ = canvas._project(scene["xyz"])
        self.assertLess(projected[2, 1], projected[0, 1])
        self.assertEqual(canvas.pick_at(*projected[0]), 100003)
        # Dragging right should move a front-facing point rightward; dragging down should move it downward.
        front_pt = np.array([[0., 2., 0.]])
        before_xy, _, _ = canvas._project(front_pt)
        QTest.mousePress(canvas, Qt.LeftButton, pos=QPoint(100, 100))
        from PyQt5.QtGui import QMouseEvent
        from PyQt5.QtCore import QEvent
        canvas.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, QPoint(140, 100), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        after_right_xy, _, _ = canvas._project(front_pt)
        self.assertGreater(after_right_xy[0, 0], before_xy[0, 0])
        canvas.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, QPoint(140, 130), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        after_down_xy, _, _ = canvas._project(front_pt)
        self.assertGreater(after_down_xy[0, 1], after_right_xy[0, 1])
        QTest.mouseRelease(canvas, Qt.LeftButton, pos=QPoint(140, 130))
        canvas.edl = True
        canvas.set_scene(self.scene)
        canvas._render()
        img_edl = canvas._image.copy()
        canvas.edl = False
        canvas._render()
        img_flat = canvas._image.copy()
        self.assertNotEqual(img_edl, img_flat)
        canvas._timer.stop()
        canvas._settle.stop()
        canvas.close()
        app.processEvents()

    def test_click_table_inspector_isolation_and_export_work_together(self):
        window = ForestMetricsWindow(QSettings(str(self.root / "gui.ini"), QSettings.IniFormat))
        window.show()
        try:
            self.assertTrue(window.open_result_directory(self.output))
            self.assertFalse(window.use_segmentation_result({"output_directory": "other"}))
            wait_for(window)
            work = window.workspace
            self.assertEqual(work.table.rowCount(), 2)
            canvas = work.canvas
            canvas.show_labels = False
            canvas._render()
            visible = np.flatnonzero(canvas._pixel_ids == 100003)
            self.assertGreater(len(visible), 0)
            x, y = canvas._pixels[visible[len(visible)//2]]
            QTest.mouseClick(canvas, Qt.LeftButton, pos=QPoint(int(x), int(y)))
            self.assertEqual(work.selected_id, 100003)
            self.assertAlmostEqual(float(work.detail_labels["DBH_cm"].text().split()[0]), 50., delta=.1)
            self.assertIn("EPSG:32650", work.detail_labels["RTK_CRS"].text())
            self.assertIn("° E", work.detail_labels["Longitude_deg"].text())
            self.assertIn("° N", work.detail_labels["Latitude_deg"].text())
            self.assertIn("m", work.detail_labels["Z_Base_m"].text())
            self.assertIn("m", work.detail_labels["Z_Top_m"].text())
            self.assertIn("预览抽样", work.summary.text())
            work.copy_rtk_button.click()
            self.assertIn("TreeID: 100003", QApplication.clipboard().text())
            idx_4509 = work.rtk_crs_combo.findData("EPSG:4509")
            self.assertGreater(idx_4509, 0)
            work.rtk_crs_combo.setCurrentIndex(idx_4509)
            self.assertIn("EPSG:4509", work.detail_labels["RTK_CRS"].text())
            self.assertIn("° E", work.detail_labels["Longitude_deg"].text())
            self.assertEqual(window.settings.value("metrics/fallback_crs"), "EPSG:4509")
            idx_4498 = work.rtk_crs_combo.findData("EPSG:4498")
            work.rtk_crs_combo.setCurrentIndex(idx_4498)
            self.assertIn("超出该坐标系范围", work.detail_labels["Longitude_deg"].text())
            work.rtk_crs_combo.setCurrentIndex(0)
            self.assertIn("EPSG:32650", work.detail_labels["RTK_CRS"].text())
            self.assertEqual(work.table.item(work.table.currentRow(), 0).text(), "100003")
            work.isolate_button.click()
            wait_for(window)
            self.assertTrue(canvas.isolated)
            self.assertEqual(len(canvas.scene["ids"]), int(work.rows[100003]["NPoints"]))
            work.overview_button.click()
            self.assertFalse(canvas.isolated)
            work.table.sortItems(1, Qt.DescendingOrder)
            work.select_tree(7)
            self.assertAlmostEqual(float(work.detail_labels["DBH_cm"].text().split()[0]), 30., delta=.1)
            work.export_to(self.root, [7])
            wait_for(window)
            self.assertTrue(work.last_export["original_records_verified"])
        finally:
            if window.scene_worker is not None:
                window.scene_worker.stop()
                window.scene_worker.wait(30000)
                app.processEvents()
            window.close()

    def test_goslam_control_point_crs_detection_and_projection(self):
        from PointCloud.forest_rtk import detect_crs, parse_control_point_file, project_to_lonlat
        cp = self.root / "ControlPoint.txt"
        cp.write_text(
            "the  x, y and z is 455048.248 4388334.291 16.143 \n"
            "the gps x, y and z is 3937.66801331 11628.58567828 16.14320000 \n"
            "degree: 6\n"
            "ellipsoid: cgcs2000\n",
            encoding="utf-8",
        )
        parsed = parse_control_point_file(cp)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["crs"], "EPSG:4509")
        self.assertLess(parsed["control_point_error_m"], 0.01)
        detected = detect_crs(self.root / "dummy.laz", header=None)
        self.assertEqual(detected["crs"], "EPSG:4509")
        self.assertEqual(detected["crs_source"], "control_point_txt")
        lons, lats = project_to_lonlat([455048.248], [4388334.291], "EPSG:4509")
        self.assertAlmostEqual(lons[0], 116 + 28.58567828 / 60.0, places=6)
        self.assertAlmostEqual(lats[0], 39 + 37.66801331 / 60.0, places=6)
        cp.unlink()

    def test_missing_crs_prompts_user_and_persists_selected_fallback_crs(self):
        # Create a LAS without any CRS VLR or ControlPoint.txt (like cropped GoSLAM LAZ).
        with tempfile.TemporaryDirectory() as tmp:
            no_crs_dir = Path(tmp)
            src = laspy.read(self.source)
            src.header.vlrs = laspy.vlrs.vlrlist.VLRList([v for v in src.header.vlrs if v.user_id != "LASF_Projection"])
            src.header.global_encoding.wkt = False
            no_crs_laz = no_crs_dir / "goslam_like.laz"
            src.write(no_crs_laz)
            res = run_metrics(no_crs_laz, no_crs_dir, coordinates_in_metres=True)
            ini = str(no_crs_dir / "fallback.ini")
            w1 = ForestMetricsWindow(QSettings(ini, QSettings.IniFormat))
            try:
                w1.open_result_directory(res["output_directory"])
                wait_for(w1)
                w1.workspace.select_tree(7)
                self.assertIn("请在上方选择坐标系", w1.workspace.detail_labels["Longitude_deg"].text())
                idx = w1.workspace.rtk_crs_combo.findData("EPSG:4509")
                w1.workspace.rtk_crs_combo.setCurrentIndex(idx)
                self.assertIn("° E", w1.workspace.detail_labels["Longitude_deg"].text())
                self.assertIn("° N", w1.workspace.detail_labels["Latitude_deg"].text())
            finally:
                if w1.scene_worker is not None:
                    w1.scene_worker.stop()
                    w1.scene_worker.wait(30000)
                w1.close()
                app.processEvents()
            w2 = ForestMetricsWindow(QSettings(ini, QSettings.IniFormat))
            try:
                w2.open_result_directory(res["output_directory"])
                wait_for(w2)
                w2.workspace.select_tree(7)
                self.assertIn("EPSG:4509", w2.workspace.detail_labels["RTK_CRS"].text())
                self.assertIn("已保存默认坐标系", w2.workspace.detail_labels["RTK_CRS_Source"].text())
                self.assertIn("° E", w2.workspace.detail_labels["Longitude_deg"].text())
                self.assertIn("° N", w2.workspace.detail_labels["Latitude_deg"].text())
            finally:
                if w2.scene_worker is not None:
                    w2.scene_worker.stop()
                    w2.scene_worker.wait(30000)
                w2.close()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
