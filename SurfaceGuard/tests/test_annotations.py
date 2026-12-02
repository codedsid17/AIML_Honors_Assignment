
import pytest

from surfaceguard.annotations import (
    AnnotationError,
    BoundingBox,
    parse_annotation,
)


VALID_XML = """<?xml version="1.0"?>
<annotation>
    <filename>crazing_1.jpg</filename>
    <size>
        <width>200</width>
        <height>200</height>
    </size>
    <object>
        <name>crazing</name>
        <pose>Unspecified</pose>
        <truncated>0</truncated>
        <difficult>1</difficult>
        <bndbox>
            <xmin>10</xmin>
            <ymin>20</ymin>
            <xmax>80</xmax>
            <ymax>100</ymax>
        </bndbox>
    </object>
    <object>
        <name>scratches</name>
        <truncated>1</truncated>
        <difficult>0</difficult>
        <bndbox>
            <xmin>100</xmin>
            <ymin>110</ymin>
            <xmax>150</xmax>
            <ymax>170</ymax>
        </bndbox>
    </object>
</annotation>
"""


def write_xml(tmp_path, content=VALID_XML):
    path = tmp_path / "sample.xml"
    path.write_text(content, encoding="utf-8")
    return path


def test_parse_valid_annotation(tmp_path):
    annotation = parse_annotation(write_xml(tmp_path))

    assert annotation.filename == "crazing_1.jpg"
    assert annotation.width == 200
    assert annotation.height == 200
    assert annotation.n_boxes == 2


def test_annotation_labels_are_sorted_and_unique(tmp_path):
    annotation = parse_annotation(write_xml(tmp_path))

    assert annotation.labels == ("crazing", "scratches")


def test_bounding_box_dimensions():
    box = BoundingBox("crazing", 10, 20, 80, 100)

    assert box.width == 70
    assert box.height == 80


def test_bounding_box_flags(tmp_path):
    annotation = parse_annotation(write_xml(tmp_path))

    assert annotation.boxes[0].difficult is True
    assert annotation.boxes[1].truncated is True


def test_missing_annotation_file_raises_error(tmp_path):
    with pytest.raises(AnnotationError):
        parse_annotation(tmp_path / "missing.xml")


def test_malformed_xml_raises_error(tmp_path):
    path = write_xml(tmp_path, "<annotation><broken>")
    with pytest.raises(AnnotationError):
        parse_annotation(path)


def test_missing_filename_raises_error(tmp_path):
    content = VALID_XML.replace(
        "<filename>crazing_1.jpg</filename>", ""
    )
    with pytest.raises(AnnotationError):
        parse_annotation(write_xml(tmp_path, content))


def test_missing_size_raises_error(tmp_path):
    content = VALID_XML.replace(
        """<size>
        <width>200</width>
        <height>200</height>
    </size>""",
        ""
    )
    with pytest.raises(AnnotationError):
        parse_annotation(write_xml(tmp_path, content))


def test_non_integer_dimensions_raise_error(tmp_path):
    content = VALID_XML.replace("<width>200</width>", "<width>abc</width>")
    with pytest.raises(AnnotationError):
        parse_annotation(write_xml(tmp_path, content))


def test_zero_image_dimensions_raise_error(tmp_path):
    content = VALID_XML.replace("<width>200</width>", "<width>0</width>")
    with pytest.raises(AnnotationError):
        parse_annotation(write_xml(tmp_path, content))


def test_out_of_bounds_box_raises_error(tmp_path):
    content = VALID_XML.replace(
        "<xmax>80</xmax>", "<xmax>250</xmax>"
    )
    with pytest.raises(AnnotationError):
        parse_annotation(write_xml(tmp_path, content))


def test_empty_box_raises_error(tmp_path):
    content = VALID_XML.replace(
        "<xmax>80</xmax>", "<xmax>10</xmax>"
    )
    with pytest.raises(AnnotationError):
        parse_annotation(write_xml(tmp_path, content))
