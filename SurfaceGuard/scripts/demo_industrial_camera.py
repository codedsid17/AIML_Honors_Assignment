"""Demo of IndustrialCamera on one of YOUR real NEU-DET images.

Usage (from the SurfaceGuard-AI folder, with the virtual environment active):

    python scripts/demo_industrial_camera.py "C:/path/to/NEU-DET/.../crazing_1.jpg"

Add --no-display to skip the picture window (only print the results).

The image is only read, never changed.
"""
import argparse
import sys
from pathlib import Path

from surfaceguard import ImageValidationError, IndustrialCamera


def show_image(frame):
    """Display the captured image in a window (needs matplotlib)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib is not installed, so no picture is shown: pip install matplotlib)")
        return
    plt.imshow(frame.image, cmap="gray" if frame.mode == "L" else None)
    plt.title(f"{frame.path.name}  ({frame.width}x{frame.height}, {frame.mode})")
    plt.axis("off")
    plt.show()  # the script waits here until you close the window


def main():
    parser = argparse.ArgumentParser(description="IndustrialCamera demo")
    parser.add_argument("image", help="path to one real NEU-DET image")
    parser.add_argument("--no-display", action="store_true",
                        help="do not open a picture window")
    args = parser.parse_args()

    camera = IndustrialCamera("CAM-01", "LINE-A", expected_resolution=(200, 200))
    print("Camera:", camera)

    # ------------------------------------------------------------------ 1. real image
    print("\n1) Capture a real image")
    try:
        frame = camera.capture(args.image)
    except (FileNotFoundError, ImageValidationError) as err:
        print(f"   Could not capture '{args.image}': {type(err).__name__} -> {err}")
        sys.exit(1)
    print("   frame            :", frame)
    print(f"   dimensions       : width={frame.width}, height={frame.height} (width x height)")
    print("   NumPy array shape:", frame.image.shape, "= (height, width, channels)")
    print("   array dtype      :", frame.image.dtype)

    # ------------------------------------------------------------ 2. FileNotFoundError
    print("\n2) Capture a file that does not exist")
    missing = Path(args.image).with_name("no_such_image.jpg")
    try:
        camera.capture(missing)
    except FileNotFoundError as err:
        print("   FileNotFoundError ->", err)

    # ----------------------------------------------------- 3. ResolutionCorruptError
    print("\n3) Same real image, but with a camera that expects 640x480")
    wrong_camera = IndustrialCamera("CAM-02", "LINE-B", expected_resolution=(640, 480))
    try:
        wrong_camera.capture(args.image)
    except ImageValidationError as err:
        # ResolutionCorruptError is a subclass of ImageValidationError
        print(f"   {type(err).__name__} ->", err)

    # --------------------------------------------------------------------- summary
    print("\nFinal state of both cameras:")
    print("  ", camera)
    print("  ", wrong_camera)

    if not args.no_display:
        show_image(frame)


if __name__ == "__main__":
    main()