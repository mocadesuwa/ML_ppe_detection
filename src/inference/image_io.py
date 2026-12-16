"""Decode uploaded static images for inference."""
import io
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError
from PIL.Image import open as open_pillow_image

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000


class ImageInputError(ValueError):
    """The input cannot be accepted by the upload API."""


class OversizedImageError(ImageInputError):
    """The image exceeds the decoded pixel limit."""


def decode_image(content: bytes) -> Image.Image:
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise ImageInputError("请选择不超过8MB的静态图片。")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            # Keep the normal Pillow decoder when an optional model patches Image.open.
            with open_pillow_image(io.BytesIO(content)) as opened:
                if opened.format not in {"JPEG", "PNG", "BMP", "WEBP"} or getattr(opened, "n_frames", 1) != 1:
                    raise ImageInputError("只支持静态JPG、PNG、BMP和WebP，不支持动图。")
                if min(opened.size) < 16:
                    raise ImageInputError("图片尺寸需至少16×16，且总像素不超过1600万。")
                if opened.width * opened.height > MAX_IMAGE_PIXELS:
                    raise OversizedImageError("图片尺寸需至少16×16，且总像素不超过1600万。")
                opened.verify()
            with open_pillow_image(io.BytesIO(content)) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ImageInputError("图片无法读取，请使用完整、尺寸合适的静态图片。") from error
