"""Parse Pascal VOC-style XML annotations used by NEU-DET."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


class AnnotationError(ValueError):
    """Raised when an annotation XML file is missing or invalid."""


@dataclass(frozen=True)
class BoundingBox:
    label: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    difficult: bool = False
    truncated: bool = False

    @property
    def width(self):
        return max(0, self.xmax - self.xmin)

    @property
    def height(self):
        return max(0, self.ymax - self.ymin)


@dataclass(frozen=True)
class Annotation:
    filename: str
    width: int
    height: int
    boxes: tuple[BoundingBox, ...]

    @property
    def labels(self):
        return tuple(sorted({box.label for box in self.boxes}))

    @property
    def n_boxes(self):
        return len(self.boxes)


def _required_text(parent, tag, source):
    element = parent.find(tag)
    if element is None or element.text is None or not element.text.strip():
        raise AnnotationError(f"{source}: missing or empty <{tag}>")
    return element.text.strip()


def parse_annotation(xml_path):
    """Parse one XML file and return an Annotation with all object boxes."""
    path = Path(xml_path)
    if not path.is_file():
        raise AnnotationError(f"Annotation file not found: {path}")
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise AnnotationError(f"Cannot parse {path}: {exc}") from exc

    filename = _required_text(root, "filename", path)
    size = root.find("size")
    if size is None:
        raise AnnotationError(f"{path}: missing <size>")
    try:
        width = int(_required_text(size, "width", path))
        height = int(_required_text(size, "height", path))
    except ValueError as exc:
        raise AnnotationError(f"{path}: image dimensions must be integers") from exc
    if width <= 0 or height <= 0:
        raise AnnotationError(f"{path}: image dimensions must be positive")

    boxes = []
    for index, obj in enumerate(root.findall("object"), start=1):
        label = _required_text(obj, "name", path)
        bndbox = obj.find("bndbox")
        if bndbox is None:
            raise AnnotationError(f"{path}: object {index} has no <bndbox>")
        try:
            coords = [int(_required_text(bndbox, key, path))
                      for key in ("xmin", "ymin", "xmax", "ymax")]
        except ValueError as exc:
            raise AnnotationError(
                f"{path}: object {index} coordinates must be integers"
            ) from exc
        xmin, ymin, xmax, ymax = coords
        if xmin < 0 or ymin < 0 or xmax > width or ymax > height:
            raise AnnotationError(
                f"{path}: object {index} bounding box lies outside image bounds"
            )
        if xmax <= xmin or ymax <= ymin:
            raise AnnotationError(f"{path}: object {index} has an empty bounding box")

        boxes.append(BoundingBox(
            label=label, xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax,
            difficult=(obj.findtext("difficult") or "0").strip() == "1",
            truncated=(obj.findtext("truncated") or "0").strip() == "1",
        ))

    return Annotation(filename, width, height, tuple(boxes))
