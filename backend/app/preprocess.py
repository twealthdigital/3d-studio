"""Image validation, background removal and framing."""
import io

from PIL import Image, ImageOps

from . import config

ALLOWED = {"JPEG", "PNG", "WEBP"}


class ImageError(ValueError):
    pass


def validate(raw: bytes, name: str) -> Image.Image:
    if len(raw) > config.MAX_FILE_BYTES:
        raise ImageError(f"{name} is larger than 10 MB")
    try:
        img = Image.open(io.BytesIO(raw))
        if img.format not in ALLOWED:
            raise ImageError(f"{name} must be JPG, PNG or WEBP")
        if img.width * img.height > config.MAX_PIXELS:
            raise ImageError(f"{name} has too many pixels")
        img.load()
    except ImageError:
        raise
    except Exception:
        raise ImageError(f"{name} is not a readable image")
    if min(img.size) < 64:
        raise ImageError(f"{name} is too small (minimum 64 px)")
    return ImageOps.exif_transpose(img).convert("RGBA")


def remove_background(img: Image.Image) -> Image.Image:
    """Keep an existing cut out, otherwise segment with rembg."""
    if img.getchannel("A").getextrema()[0] < 250:
        return img
    try:
        from rembg import remove
    except ImportError:
        raise ImageError("Background removal is not installed. Upload a transparent PNG "
                         "or install requirements-ai.txt")
    return remove(img)


def frame_object(img: Image.Image, fill: float = 0.85, size: int = 512) -> Image.Image:
    """Crop to the object and centre it on a square transparent canvas."""
    box = img.getchannel("A").point(lambda a: 255 if a > 20 else 0).getbbox()
    if box is None:
        raise ImageError("No object was found in the image")
    obj = img.crop(box)
    side = int(max(obj.size) / fill)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(obj, ((side - obj.width) // 2, (side - obj.height) // 2))
    return canvas.resize((size, size), Image.LANCZOS)


def on_grey(img: Image.Image) -> Image.Image:
    bg = Image.new("RGBA", img.size, (127, 127, 127, 255))
    return Image.alpha_composite(bg, img).convert("RGB")


def prepare(img: Image.Image) -> Image.Image:
    return frame_object(remove_background(img))
