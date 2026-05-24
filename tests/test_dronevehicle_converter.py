from __future__ import annotations

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.convert_dronevehicle_to_yolo import (  # noqa: E402
    convert_split,
    object_xyxy,
    yolo_line_from_object,
)


def object_from_xml(xml_text: str) -> ET.Element:
    return ET.fromstring(xml_text).find("object")


class DroneVehicleConverterTest(unittest.TestCase):
    def test_polygon_object_is_converted_to_axis_aligned_yolo_box(self) -> None:
        obj = object_from_xml(
            """
            <annotation>
              <object>
                <name>car</name>
                <polygon>
                  <x1>10</x1><y1>20</y1>
                  <x2>30</x2><y2>10</y2>
                  <x3>40</x3><y3>50</y3>
                  <x4>5</x4><y4>45</y4>
                </polygon>
              </object>
            </annotation>
            """
        )

        self.assertEqual(object_xyxy(obj), (5.0, 10.0, 40.0, 50.0))
        converted = yolo_line_from_object(obj, width=100, height=100)

        self.assertIsNotNone(converted)
        self.assertEqual(converted.line, "0 0.22500000 0.30000000 0.35000000 0.40000000")

    def test_bndbox_object_is_converted_to_yolo_box(self) -> None:
        obj = object_from_xml(
            """
            <annotation>
              <object>
                <name>truck</name>
                <bndbox>
                  <xmin>20</xmin><ymin>30</ymin>
                  <xmax>60</xmax><ymax>90</ymax>
                </bndbox>
              </object>
            </annotation>
            """
        )

        converted = yolo_line_from_object(obj, width=100, height=120)

        self.assertIsNotNone(converted)
        self.assertEqual(converted.line, "0 0.40000000 0.50000000 0.40000000 0.50000000")

    def test_freight_typo_names_are_kept_as_vehicle(self) -> None:
        for raw_name in ("feright car", "feright_car", "freight car", "freight_car"):
            obj = object_from_xml(
                f"""
                <annotation>
                  <object>
                    <name>{raw_name}</name>
                    <bndbox>
                      <xmin>0</xmin><ymin>0</ymin>
                      <xmax>10</xmax><ymax>10</ymax>
                    </bndbox>
                  </object>
                </annotation>
                """
            )

            converted = yolo_line_from_object(obj, width=100, height=100)

            self.assertIsNotNone(converted)
            self.assertTrue(converted.line.startswith("0 "))

    def test_end_to_end_conversion_handles_empty_missing_and_clipped_boxes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            source_root = tmp_root / "source"
            image_dir = source_root / "valimg"
            label_dir = source_root / "vallabel"
            output_root = tmp_root / "out"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)

            for stem in ("00001", "00002", "00003"):
                Image.new("RGB", (100, 100), color=(0, 0, 0)).save(image_dir / f"{stem}.jpg")

            (label_dir / "00001.xml").write_text(
                """
                <annotation>
                  <object>
                    <name>car</name>
                    <bndbox>
                      <xmin>90</xmin><ymin>10</ymin>
                      <xmax>120</xmax><ymax>30</ymax>
                    </bndbox>
                  </object>
                  <object>
                    <name>car</name>
                  </object>
                </annotation>
                """,
                encoding="utf-8",
            )
            (label_dir / "00002.xml").write_text("<annotation></annotation>\n", encoding="utf-8")
            (label_dir / "00003.xml").write_text(
                """
                <annotation>
                  <object>
                    <name>person</name>
                    <bndbox>
                      <xmin>0</xmin><ymin>0</ymin>
                      <xmax>10</xmax><ymax>10</ymax>
                    </bndbox>
                  </object>
                </annotation>
                """,
                encoding="utf-8",
            )

            stats = convert_split(
                source_root=source_root,
                output_root=output_root,
                split="val",
                modality="rgb",
                class_scope="all_vehicle",
                image_mode="symlink",
                overwrite=False,
            )

            self.assertEqual(stats.images, 3)
            self.assertEqual(stats.boxes, 1)
            self.assertEqual(stats.empty_labels, 2)
            self.assertEqual(stats.skipped_missing_box, 1)
            self.assertEqual(stats.skipped_unknown_class, 1)
            self.assertEqual(stats.clipped_boxes, 1)
            self.assertTrue((output_root / "images" / "val" / "00001.jpg").is_symlink())
            self.assertEqual(
                (output_root / "labels" / "val" / "00001.txt").read_text(encoding="utf-8"),
                "0 0.95000000 0.20000000 0.10000000 0.20000000\n",
            )
            self.assertEqual((output_root / "labels" / "val" / "00002.txt").read_text(encoding="utf-8"), "")
            self.assertIn("0: vehicle", (output_root / "data.yaml").read_text(encoding="utf-8"))

    def test_car_only_scope_skips_other_vehicle_categories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            source_root = tmp_root / "source"
            image_dir = source_root / "valimg"
            label_dir = source_root / "vallabel"
            output_root = tmp_root / "out"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            Image.new("RGB", (100, 100), color=(0, 0, 0)).save(image_dir / "00001.jpg")
            (label_dir / "00001.xml").write_text(
                """
                <annotation>
                  <object>
                    <name>car</name>
                    <bndbox>
                      <xmin>0</xmin><ymin>0</ymin>
                      <xmax>10</xmax><ymax>10</ymax>
                    </bndbox>
                  </object>
                  <object>
                    <name>truck</name>
                    <bndbox>
                      <xmin>20</xmin><ymin>20</ymin>
                      <xmax>40</xmax><ymax>40</ymax>
                    </bndbox>
                  </object>
                </annotation>
                """,
                encoding="utf-8",
            )

            stats = convert_split(
                source_root=source_root,
                output_root=output_root,
                split="val",
                modality="rgb",
                class_scope="car_only",
                image_mode="symlink",
                overwrite=False,
            )

            self.assertEqual(stats.boxes, 1)
            self.assertEqual(stats.skipped_unknown_class, 1)
            self.assertEqual(len((output_root / "labels" / "val" / "00001.txt").read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
