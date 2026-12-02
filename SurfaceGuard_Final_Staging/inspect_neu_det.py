"""
inspect_neu_det.py  --  Step 0 of SurfaceGuard AI (read-only inspection)

Usage (from any folder):
    python inspect_neu_det.py "C:/path/to/your/extracted/NEU-DET"

What it does (it NEVER modifies the dataset):
  1. Prints the folder structure (folders + file counts by extension)
  2. Counts images per class (and per train/validation split if present)
  3. Detects the annotation format (Pascal VOC XML or other)
  4. Opens every image to find corrupted / unreadable files, records sizes
  5. Parses every XML, checks bounding boxes, and cross-checks labels:
        folder name  vs  filename prefix  vs  XML <object><name>
  6. Saves a sample grid (one image per class, with and without boxes)
  7. Inspects Python, RAM, CPU, GPU/CUDA, Java and installed package versions
  8. Writes everything to inspection_report.json

Only needs the standard library. Pillow, matplotlib, psutil and torch are
used if they are installed; missing ones are reported, not fatal.
"""
import argparse
import collections
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from importlib import metadata
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CANON = ["crazing", "inclusion", "patches", "pitted_surface",
         "rolled_in_scale", "scratches"]
SPLIT_NAMES = {"train", "training", "validation", "valid", "val", "test", "testing"}


# ----------------------------------------------------------------- helpers
def canon(text):
    """Map 'rolled-in_scale_12', 'Pitted Surface', ... -> canonical class name."""
    if not text:
        return None
    t = text.lower().replace("-", "_").replace(" ", "_")
    for c in CANON:
        if t.startswith(c):
            return c
    return None


def folder_class(path):
    for part in reversed(path.parts[:-1]):
        c = canon(part)
        if c:
            return c
    return None


def split_of(path):
    for part in path.parts:
        if part.lower() in SPLIT_NAMES:
            return part.lower()
    return "none"


# ------------------------------------------------------------ 1. structure
def print_tree(root, max_depth=4):
    print("\n=== 1. FOLDER STRUCTURE (folders with file counts by extension) ===")
    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).parts) - root_depth
        if depth > max_depth:
            dirnames[:] = []
            continue
        dirnames.sort()
        exts = collections.Counter(Path(f).suffix.lower() or "(none)" for f in filenames)
        summary = ", ".join(f"{n} x {e}" for e, n in sorted(exts.items())) or "no files"
        print(f"{'  ' * depth}{Path(dirpath).name or dirpath}/  [{summary}]")


# --------------------------------------------------------------- 4. images
def check_image(path):
    try:
        from PIL import Image
    except ImportError:
        return {"status": "pillow_missing"}
    try:
        with Image.open(path) as im:
            im.verify()  # cheap integrity check
        with Image.open(path) as im:
            im.load()  # full decode catches truncated files
            return {"status": "ok", "size": list(im.size), "mode": im.mode}
    except Exception as exc:  # noqa: BLE001 - we want to report anything
        return {"status": "corrupt", "error": repr(exc)}


# ------------------------------------------------------------------ 5. xml
def parse_voc(path):
    try:
        root = ET.parse(path).getroot()
        size = root.find("size")
        w = int(size.findtext("width"))
        h = int(size.findtext("height"))
        objs = []
        for o in root.findall("object"):
            b = o.find("bndbox")
            box = [int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")]
            objs.append({"name": o.findtext("name"), "box": box})
        return {"ok": True, "filename": root.findtext("filename"),
                "width": w, "height": h, "objects": objs}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": repr(exc)}


# ----------------------------------------------------------- 6. sample grid
def save_sample_grid(samples, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from PIL import Image
    except ImportError as exc:
        print(f"  (skipping sample grid, missing package: {exc.name})")
        return None
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.5))
    for col, cls in enumerate(CANON):
        item = samples.get(cls)
        for row in (0, 1):
            ax = axes[row][col]
            ax.axis("off")
            if not item:
                ax.set_title(f"{cls}\n(no image found)", fontsize=9)
                continue
            with Image.open(item["path"]) as im:
                ax.imshow(im, cmap="gray")
            if row == 0:
                ax.set_title(cls, fontsize=10)
            else:
                boxes = (item.get("xml") or {}).get("objects", [])
                for b in boxes:
                    x1, y1, x2, y2 = b["box"]
                    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                                           fill=False, edgecolor="red", linewidth=2))
                ax.set_title(f"{len(boxes)} box(es)" if boxes else "no XML boxes",
                             fontsize=9)
    fig.suptitle("NEU-DET samples: raw (top) and with XML boxes (bottom)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return str(out_path)


# ------------------------------------------------------------ 7. environment
def pkg_version(dist):
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return (r.stdout + r.stderr).strip()
    except Exception:  # noqa: BLE001
        return None


def inspect_environment():
    info = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
    }
    try:
        import psutil
        vm = psutil.virtual_memory()
        info["ram_total_gb"] = round(vm.total / 2**30, 1)
        info["ram_available_gb"] = round(vm.available / 2**30, 1)
        info["cpu_physical_cores"] = psutil.cpu_count(logical=False)
        info["disk_free_gb"] = round(shutil.disk_usage(Path.cwd()).free / 2**30, 1)
    except ImportError:
        info["ram_total_gb"] = "unknown (pip install psutil)"

    info["nvidia_smi"] = (run(["nvidia-smi",
                               "--query-gpu=name,memory.total,driver_version",
                               "--format=csv,noheader"])
                          if shutil.which("nvidia-smi") else "nvidia-smi not found")
    java = run(["java", "-version"]) if shutil.which("java") else None
    info["java"] = java.splitlines()[0] if java else "not found (PySpark needs Java 17)"

    torch_info = {"installed": False}
    try:
        torch = importlib.import_module("torch")
        torch_info = {
            "installed": True,
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_build": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "xpu_available": bool(hasattr(torch, "xpu") and torch.xpu.is_available()),
        }
    except Exception as exc:  # noqa: BLE001
        torch_info["note"] = repr(exc)
    info["torch"] = torch_info

    dists = ["numpy", "pandas", "patsy", "statsmodels", "scikit-learn", "numba",
             "matplotlib", "seaborn", "h5py", "pyspark", "torch", "torchvision",
             "fastai", "pillow", "psutil", "notebook", "build", "wheel", "pytest"]
    info["packages"] = {d: pkg_version(d) for d in dists}
    return info


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Read-only NEU-DET inspection")
    ap.add_argument("dataset_root", help="Path to the extracted NEU-DET folder")
    ap.add_argument("--out", default=".", help="Where to write the report/figure")
    args = ap.parse_args()

    root = Path(args.dataset_root).expanduser().resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        sys.exit(f"ERROR: {root} is not a directory")

    print(f"Dataset root: {root}")
    print_tree(root)

    all_files = [p for p in root.rglob("*") if p.is_file()]
    images = sorted(p for p in all_files if p.suffix.lower() in IMG_EXT)
    xmls = sorted(p for p in all_files if p.suffix.lower() == ".xml")
    others = [p for p in all_files
              if p.suffix.lower() not in IMG_EXT and p.suffix.lower() != ".xml"]
    other_exts = collections.Counter(p.suffix.lower() or "(none)" for p in others)

    # ---- 2. counts per class / split
    print("\n=== 2. IMAGE COUNTS ===")
    print(f"Total images: {len(images)}   XML files: {len(xmls)}   "
          f"other files: {len(others)} {dict(other_exts) if others else ''}")
    print("Image extensions:",
          dict(collections.Counter(p.suffix.lower() for p in images)))
    counts = collections.defaultdict(collections.Counter)  # split -> class -> n
    unknown_class = []
    for p in images:
        c = folder_class(p) or canon(p.stem)
        if c is None:
            unknown_class.append(str(p.relative_to(root)))
            c = "UNKNOWN"
        counts[split_of(p)][c] += 1
    for split, cnt in sorted(counts.items()):
        print(f"\n  split = {split!r}  (total {sum(cnt.values())})")
        for c in CANON + (["UNKNOWN"] if "UNKNOWN" in cnt else []):
            print(f"    {c:<16} {cnt.get(c, 0)}")
    if unknown_class:
        print(f"  WARNING: {len(unknown_class)} images with no recognisable class, "
              f"e.g. {unknown_class[:3]}")

    # ---- 3. annotation format
    print("\n=== 3. ANNOTATION FORMAT ===")
    if xmls:
        sample = parse_voc(xmls[0])
        if sample["ok"]:
            print(f"Pascal VOC-style XML detected ({len(xmls)} files). Example "
                  f"{xmls[0].name}: {sample['width']}x{sample['height']}, "
                  f"{len(sample['objects'])} object(s): {sample['objects'][:2]}")
        else:
            print(f"XML files found but first one is not VOC-style: {sample['error']}")
    else:
        print("No XML annotations found.")
    if others:
        print(f"Other non-image files present (could be annotations): {dict(other_exts)}")

    # ---- 4. image integrity
    print("\n=== 4. IMAGE INTEGRITY ===")
    img_info = {}
    for i, p in enumerate(images, 1):
        img_info[p] = check_image(p)
        if i % 500 == 0:
            print(f"  checked {i}/{len(images)}...")
    status = collections.Counter(v["status"] for v in img_info.values())
    print("Status:", dict(status))
    corrupt = [str(p.relative_to(root)) for p, v in img_info.items()
               if v["status"] == "corrupt"]
    sizes = collections.Counter(tuple(v["size"]) for v in img_info.values()
                                if v["status"] == "ok")
    modes = collections.Counter(v["mode"] for v in img_info.values()
                                if v["status"] == "ok")
    print("Image sizes (w, h):", dict(sizes))
    print("Colour modes:", dict(modes))
    print("Corrupted/unreadable:", corrupt if corrupt else "none")

    # ---- 5. XML checks + label cross-check
    print("\n=== 5. ANNOTATION CHECKS ===")
    xml_by_key = {(split_of(p), p.stem): p for p in xmls}
    parsed = {}
    bad_xml, bad_boxes, label_mismatch = [], [], []
    no_xml_for_image, label_stats = [], collections.Counter()
    for k, p in xml_by_key.items():
        r = parse_voc(p)
        parsed[k] = r
        if not r["ok"]:
            bad_xml.append((str(p.relative_to(root)), r["error"]))
            continue
        if not r["objects"]:
            bad_boxes.append((p.name, "no <object> elements"))
        for o in r["objects"]:
            label_stats[canon(o["name"]) or f"UNKNOWN:{o['name']}"] += 1
            x1, y1, x2, y2 = o["box"]
            if not (0 <= x1 < x2 <= r["width"] and 0 <= y1 < y2 <= r["height"]):
                bad_boxes.append((p.name, f"box {o['box']} outside "
                                          f"{r['width']}x{r['height']} or degenerate"))
    for p in images:
        k = (split_of(p), p.stem)
        r = parsed.get(k)
        if r is None:
            no_xml_for_image.append(str(p.relative_to(root)))
            continue
        if not r["ok"]:
            continue
        names = {canon(o["name"]) for o in r["objects"]}
        fc, nc = folder_class(p), canon(p.stem)
        labels = {x for x in (fc, nc) if x}
        if len(labels) > 1 or (labels and names and names != labels):
            label_mismatch.append((str(p.relative_to(root)), sorted(labels), sorted(
                n for n in names if n)))
        iw = img_info[p].get("size")
        if iw and (iw[0], iw[1]) != (r["width"], r["height"]):
            label_mismatch.append((str(p.relative_to(root)),
                                   f"image size {iw} != XML size "
                                   f"{r['width']}x{r['height']}", ""))
    xml_without_image = [str(p.relative_to(root)) for k, p in xml_by_key.items()
                         if not any((split_of(i), i.stem) == k for i in images)] \
        if len(xmls) < 5000 else ["(skipped: too many)"]
    total_boxes = sum(len(r["objects"]) for r in parsed.values() if r["ok"])
    print(f"XML parsed OK: {sum(1 for r in parsed.values() if r['ok'])}/{len(xmls)}; "
          f"total bounding boxes: {total_boxes}")
    print("Boxes per XML label:", dict(label_stats))
    print(f"Unparseable XML: {len(bad_xml)}  Bad boxes: {len(bad_boxes)}  "
          f"Label/size mismatches: {len(label_mismatch)}")
    print(f"Images without XML: {len(no_xml_for_image)}  "
          f"XML without image: {len(xml_without_image)}")
    for title, items in (("Unparseable XML", bad_xml), ("Bad boxes", bad_boxes),
                         ("Mismatches", label_mismatch)):
        for it in items[:5]:
            print(f"   {title}: {it}")

    # ---- 6. samples
    print("\n=== 6. SAMPLE IMAGES ===")
    samples = {}
    for p in images:
        c = folder_class(p) or canon(p.stem)
        if c and c not in samples and img_info[p]["status"] == "ok":
            r = parsed.get((split_of(p), p.stem))
            samples[c] = {"path": str(p), "xml": r if r and r["ok"] else None}
    grid = save_sample_grid(samples, out_dir / "inspection_samples.png")
    print("Saved:", grid)

    # ---- 7. environment
    print("\n=== 7. ENVIRONMENT ===")
    env = inspect_environment()
    print(json.dumps(env, indent=2))

    # ---- report
    report = {
        "dataset_root": str(root),
        "n_images": len(images), "n_xml": len(xmls),
        "other_file_types": dict(other_exts),
        "counts_by_split_and_class": {s: dict(c) for s, c in counts.items()},
        "image_status": dict(status), "image_sizes": {str(k): v for k, v in sizes.items()},
        "color_modes": dict(modes), "corrupt_images": corrupt,
        "xml_label_counts": dict(label_stats), "total_boxes": total_boxes,
        "unparseable_xml": bad_xml, "bad_boxes": bad_boxes[:50],
        "label_or_size_mismatches": label_mismatch[:50],
        "images_without_xml": len(no_xml_for_image),
        "xml_without_image": len(xml_without_image),
        "environment": env,
    }
    rpt = out_dir / "inspection_report.json"
    rpt.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport written to {rpt}")
    print("Paste the full terminal output back into the chat.")


if __name__ == "__main__":
    main()
