"""Images inside a System One ``state``: OpenAI-style ``image_url`` content parts.

A part is ``{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`` (``image_url`` may
also be the URL string itself). Parts may appear anywhere in the state, in any number up to the limit.

Images reach the model the way it was trained: before the text of the row, in state order. So the parts are
taken out of the state, and what is left is rendered as text. Only base64 ``data:`` URLs are accepted: the
server never fetches a URL or opens a path named by a request.
"""

from __future__ import annotations

import io
import base64
import binascii
from typing import TYPE_CHECKING, Any
from dataclasses import dataclass

if TYPE_CHECKING:
    from collections.abc import Callable

    from PIL.Image import Image

IMAGE_FORMATS = ("JPEG", "PNG", "WEBP", "GIF", "BMP")
DEFAULT_MAX_IMAGES = 8
DEFAULT_MAX_IMAGE_PIXELS = 50_000_000


class ImageError(ValueError):
    """A bad image part; ``path`` locates it inside the state."""

    def __init__(self, message: str, path: tuple = ()) -> None:
        super().__init__(message)
        self.path = path


@dataclass
class ImageSupport:
    """What a multi-modal deployment needs to accept images (text-only deployments have none)."""

    count_tokens: Callable[[Image], int]  # tokens one image takes in the model input
    # Media tokens of the tokenizer. In the text of a row with images they would be taken for another
    # image and fail the whole batch, so such requests are rejected.
    reserved_tokens: tuple[str, ...] = ()
    max_images: int = DEFAULT_MAX_IMAGES  # per request; 0: unlimited
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS  # per image; 0: unlimited


def is_image_part(value: Any) -> bool:
    return isinstance(value, dict) and value.get("type") == "image_url" and "image_url" in value


def _is_text_part(value: Any) -> bool:
    return isinstance(value, dict) and set(value) == {"type", "text"} and value["type"] == "text"


def split_images(state: Any) -> tuple[Any, list[tuple[tuple, Any]]]:
    """``(state without its image parts, [(path, image_url value), ...])``, images in state order.

    A list with image parts is a list of content parts: its ``{"type": "text", "text": ...}`` parts become their
    text, and a single remaining part stands for the whole list. An image that is the value of an object's key
    leaves ``[image N]`` there, so the key still says what the N-th image is. A state without images is
    returned unchanged.
    """
    found: list[tuple[tuple, Any]] = []

    def walk(value: Any, path: tuple) -> Any:
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if is_image_part(item):
                    found.append(((*path, key), item["image_url"]))
                    result[key] = f"[image {len(found)}]"
                else:
                    result[key] = walk(item, (*path, key))
            return result
        if isinstance(value, list):
            if not any(is_image_part(item) for item in value):
                return [walk(item, (*path, index)) for index, item in enumerate(value)]
            rest = []
            for index, item in enumerate(value):
                if is_image_part(item):
                    found.append(((*path, index), item["image_url"]))
                else:
                    rest.append(item["text"] if _is_text_part(item) else walk(item, (*path, index)))
            return rest[0] if len(rest) == 1 else rest
        return value

    if is_image_part(state):
        return "", [((), state["image_url"])]
    stripped = walk(state, ())
    return (stripped, found) if found else (state, found)


def decode_image(image_url: Any, *, max_pixels: int = 0) -> Image:
    """The RGB image of an ``image_url`` value, upright (EXIF orientation applied)."""
    from PIL import Image, ImageOps

    url = image_url.get("url") if isinstance(image_url, dict) else image_url
    if not isinstance(url, str) or not url:
        raise ImageError("'image_url' needs a 'url' string")
    header, comma, data = url.partition(",")
    if not header[:5].lower() == "data:":
        raise ImageError("Only base64 data URLs are supported (data:image/...;base64,...); remote URLs are not fetched")
    if not comma or not header.lower().endswith(";base64"):
        raise ImageError("The data URL must be base64-encoded (data:image/...;base64,...)")
    try:
        raw = base64.b64decode("".join(data.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageError(f"The image is not valid base64: {exc}") from exc
    try:
        image = Image.open(io.BytesIO(raw), formats=IMAGE_FORMATS)
        # The header gives the size: refuse a decompression bomb before its pixels are decoded.
        width, height = image.size
        if max_pixels and width * height > max_pixels:
            raise ImageError(f"The image has {width}x{height} pixels; the limit is {max_pixels} pixels")
        return ImageOps.exif_transpose(image).convert("RGB")
    except ImageError:
        raise
    except Exception as exc:  # Pillow raises many types for broken files
        raise ImageError(f"The image cannot be read ({', '.join(IMAGE_FORMATS)} are supported)") from exc


def load_state_images(parts: list[tuple[tuple, Any]], support: ImageSupport) -> list[Image]:
    """Decode the parts found by ``split_images``; raises ``ImageError`` with the path of the bad one."""
    if support.max_images and len(parts) > support.max_images:
        raise ImageError(f"At most {support.max_images} images are allowed per request", parts[support.max_images][0])
    images = []
    for path, image_url in parts:
        try:
            images.append(decode_image(image_url, max_pixels=support.max_pixels))
        except ImageError as exc:
            raise ImageError(str(exc), (*path, "image_url")) from exc
    return images
