"""
Image validation and decoding.

Responsibilities:
- Validate image source, file size, format, dimensions and image content.
- Reject corrupt, truncated, unsupported and near-uniform images.
- Protect against oversized/decompression-bomb images.
- Support paths, bytes, bytearray and BytesIO.
- Preserve reusable BytesIO streams.
- Apply EXIF orientation and RGB conversion consistently.

Limits default to the active input-gate contract.
Validation failures return ImageValidationResult; unexpected programming
errors are not silently hidden.
"""

import io, warnings, tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Union

from PIL import Image, ImageOps, ImageStat
from src.config import get_config
from src.exception import InvalidImageError
from src.logger import get_logger

logger = get_logger(__name__)

REASON_UNREADABLE = "unreadable"
REASON_UNSUPPORTED_FORMAT = "unsupported_format"
REASON_FILE_TOO_LARGE = "file_too_large"
REASON_IMAGE_TOO_LARGE = "image_too_large"
REASON_TOO_SMALL = "too_small"
REASON_NEAR_UNIFORM = "near_uniform"

ImageSource = Union[str, Path, bytes, bytearray, io.BytesIO]


@dataclass(frozen=True)
class ImageValidationResult:
    valid: bool
    reason_code: Optional[str] = None
    message: str = ""
    width: Optional[int] = None
    height: Optional[int] = None
    gray_std: Optional[float] = None
    format: Optional[str] = None
    file_bytes: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_source_type(source: ImageSource) -> None:
    if not isinstance(source, (str, Path, bytes, bytearray, io.BytesIO)):
        raise TypeError("Image source must be a path, bytes, bytearray or io.BytesIO; "
            f"received {type(source).__name__}")


def _open(source: ImageSource):
    """Open an image without permanently consuming a BytesIO stream."""
    _validate_source_type(source)
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(source))
    if isinstance(source, io.BytesIO):
        source.seek(0)

    return Image.open(source)


def _size_in_bytes(source: ImageSource) -> int:
    _validate_source_type(source)
    if isinstance(source, (bytes, bytearray)):
        return len(source)
    if isinstance(source, io.BytesIO):
        return source.getbuffer().nbytes

    return Path(source).stat().st_size


def _get_limits(min_side, min_gray_std, max_bytes, max_pixels, allowed_formats):
    """Load missing limits from the active project contract."""
    if any(value is None
        for value in (min_side, min_gray_std, max_bytes, max_pixels, allowed_formats)):

        policy = get_config().policy

        min_side = policy.min_side if min_side is None else min_side
        min_gray_std = policy.min_gray_std if min_gray_std is None else min_gray_std
        max_bytes = policy.max_bytes if max_bytes is None else max_bytes
        max_pixels = policy.max_pixels if max_pixels is None else max_pixels
        allowed_formats = (policy.allowed_formats if allowed_formats is None else allowed_formats)

    if isinstance(min_side, bool) or not isinstance(min_side, int) or min_side <= 0:
        raise ValueError("min_side must be a positive integer")

    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")

    if isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels <= 0:
        raise ValueError("max_pixels must be a positive integer")

    if (isinstance(min_gray_std, bool) or not isinstance(min_gray_std, (int, float)) or min_gray_std < 0 ):
        raise ValueError("min_gray_std must be a non-negative number")

    if not allowed_formats:
        raise ValueError("allowed_formats cannot be empty")

    normalized_formats = tuple(str(fmt).strip().upper() for fmt in allowed_formats)

    if any(not fmt for fmt in normalized_formats):
        raise ValueError("allowed_formats contains an empty format")

    return (min_side, float(min_gray_std),max_bytes, max_pixels, normalized_formats)

def validate_image(source: ImageSource, min_side: Optional[int] = None, min_gray_std: Optional[float] = None, max_bytes: Optional[int] = None,
    max_pixels: Optional[int] = None, allowed_formats: Optional[tuple] = None) -> ImageValidationResult:
    """
    Validate an image without raising for ordinary invalid uploads.

    Order:
    1. Validate source type and readability.
    2. Check file size.
    3. Check actual image format.
    4. Check pixel count before full decoding.
    5. Fully decode the image.
    6. Apply EXIF orientation for dimension checks.
    7. Check minimum dimensions and grayscale variation.
    """
    (min_side,min_gray_std, max_bytes, max_pixels, allowed_formats) = _get_limits(min_side, min_gray_std, max_bytes, max_pixels, allowed_formats)

    def reject(code, message, **info):
        return ImageValidationResult(valid=False, reason_code=code, message=message, **info)
    try:
        nbytes = _size_in_bytes(source)
    except (OSError, ValueError, TypeError) as exc:
        return reject(REASON_UNREADABLE, f"Unreadable image source: {type(exc).__name__}")

    if nbytes == 0:
        return reject(REASON_UNREADABLE, "Unreadable image: empty file", file_bytes=0)

    if nbytes > max_bytes:
        return reject(REASON_FILE_TOO_LARGE,
            f"File too large: {nbytes / (1024 * 1024):.1f} MiB",file_bytes=nbytes)

    try:
        # Treat Pillow decompression-bomb warnings as errors locally.
        # This does not modify the application's global warning settings.
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            with _open(source) as image:
                image_format = image.format
                raw_width, raw_height = image.size

                info = {
                    "width": raw_width,
                    "height": raw_height,
                    "format": image_format,
                    "file_bytes": nbytes,
                }

                if not image_format or image_format.upper() not in allowed_formats:
                    return reject(REASON_UNSUPPORTED_FORMAT, f"Unsupported image format: {image_format}", **info)

                if raw_width <= 0 or raw_height <= 0:
                    return reject(REASON_UNREADABLE, "Invalid image dimensions", **info)

                if raw_width * raw_height > max_pixels:
                    return reject(REASON_IMAGE_TOO_LARGE, f"Image too large: {raw_width}x{raw_height}", **info)

                # Force decoding so truncated/corrupt files are detected.
                image.load()

                # Use the same orientation interpretation as load_rgb_image.
                oriented = ImageOps.exif_transpose(image)
                width, height = oriented.size

                gray_std = float(ImageStat.Stat(oriented.convert("L")).stddev[0])

                info.update(width=width,height=height, gray_std=gray_std)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return reject(REASON_IMAGE_TOO_LARGE,"Image rejected by Pillow decompression-bomb protection", file_bytes=nbytes)

    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        logger.debug("Image decoding failed (%s): %s", type(exc).__name__, str(exc)[:200])
        return reject(REASON_UNREADABLE, f"Unreadable image: {type(exc).__name__}", file_bytes=nbytes)

    except Exception as exc:
        # Invalid user uploads should not crash the API. Log unexpected
        # decoder failures so they can be investigated.
        logger.exception("Unexpected image validation failure")
        return reject(REASON_UNREADABLE,f"Image validation failed: {type(exc).__name__}",file_bytes=nbytes)

    finally:
        if isinstance(source, io.BytesIO):
            try:
                source.seek(0)
            except (OSError, ValueError):
                logger.warning("Could not restore uploaded BytesIO position")

    if min(width, height) < min_side:
        return reject(REASON_TOO_SMALL, f"Image too small: {width}x{height}", **info)

    if gray_std < min_gray_std:
        return reject(REASON_NEAR_UNIFORM, f"Near-uniform image (grey std {gray_std:.1f})", **info)

    return ImageValidationResult(valid=True, reason_code=None, message="ok", **info)

def require_valid_image(source: ImageSource, **limits) -> ImageValidationResult:
    """Validate an image or raise InvalidImageError."""
    result = validate_image(source, **limits)
    if not result.valid:
        raise InvalidImageError(f"{result.reason_code}: {result.message}")
    return result


def load_rgb_image(source: ImageSource) -> Image.Image:
    """
    Fully decode an image, apply EXIF orientation and convert to RGB.

    Returns a detached PIL image that remains usable after the source closes.
    BytesIO position is restored whether decoding succeeds or fails.
    """
    _validate_source_type(source)

    try:
        with _open(source) as image:
            image.load()
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            rgb.load()
            return rgb.copy()

    finally:
        if isinstance(source, io.BytesIO):
            try:
                source.seek(0)
            except (OSError, ValueError):
                logger.warning("Could not restore uploaded BytesIO position")


def _run_self_tests():
    """Run standalone image-validator tests using generated test images."""

    def make_image(size=(256, 256)):
        return Image.effect_noise(size, 100).convert("RGB")

    def save_image(image, image_format="PNG"):
        buffer = io.BytesIO()
        image.save(buffer, format=image_format)
        return buffer.getvalue()

    results = []

    def check(name, condition):
        if not condition:
            raise AssertionError(f"FAILED: {name}")
        results.append(name)
        print(f"PASS: {name}")

    # 1. Valid image
    valid_bytes = save_image(make_image())
    valid_result = validate_image(valid_bytes)
    check("Valid image bytes", valid_result.valid)

    # 2. File path
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        temp_path = Path(f.name)
        f.write(valid_bytes)

    try:
        check("Valid image path", validate_image(temp_path).valid)
    finally:
        temp_path.unlink(missing_ok=True)

    # 3. Bytes input
    check("Bytes input", validate_image(valid_bytes).valid)

    # 4. BytesIO validation and cursor reset
    stream = io.BytesIO(valid_bytes)
    stream.seek(5)
    check("BytesIO validation", validate_image(stream).valid)
    check("BytesIO validation cursor reset", stream.tell() == 0)

    # 5. RGB image loading and cursor reset
    stream.seek(0)
    rgb = load_rgb_image(stream)
    check("RGB conversion", rgb.mode == "RGB")
    check("RGB image dimensions", rgb.size == (256, 256))
    check("RGB loading cursor reset", stream.tell() == 0)

    # 6. Empty input
    check("Empty input", validate_image(b"").reason_code == REASON_UNREADABLE)

    # 7. Corrupt input
    check("Corrupt input", validate_image(b"not-an-image").reason_code == REASON_UNREADABLE)

    # 8. Too-small image
    tiny = save_image(make_image((32, 32)))
    check("Too-small image", validate_image(tiny).reason_code == REASON_TOO_SMALL)

    # 9. Near-uniform image
    uniform = Image.new("RGB", (256, 256), (128, 128, 128))
    check(
        "Near-uniform image",
        validate_image(save_image(uniform)).reason_code == REASON_NEAR_UNIFORM
    )

    # 10. Unsupported format
    gif = save_image(make_image(), "GIF")
    check(
        "Unsupported format",
        validate_image(gif).reason_code == REASON_UNSUPPORTED_FORMAT
    )

    print(f"\nIMAGE VALIDATOR: {len(results)}/{len(results)} TESTS PASSED")


def main():
    """Module entry point."""
    print("Running InsureClaim image-validator self-tests...\n")
    _run_self_tests()


if __name__ == "__main__":
    main()
