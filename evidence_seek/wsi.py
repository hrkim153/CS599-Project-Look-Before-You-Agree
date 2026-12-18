"""Read bounded image regions at 20x; preserve level-0 coordinates throughout."""
import math
import numpy as np
from PIL import Image


def otsu_mask(image):
    # Saturation separates stained tissue from a white background. Reject dark debris.
    rgb = np.asarray(image.convert("RGB"))
    saturation = np.asarray(image.convert("HSV"))[:, :, 1]
    hist = np.bincount(saturation.ravel(), minlength=256).astype(float)
    weights = np.cumsum(hist)
    weighted = np.cumsum(hist * np.arange(256))
    denominator = weights * (weights[-1] - weights)
    between = np.divide((weighted[-1] * weights - weighted * weights[-1]) ** 2,
                        denominator, out=np.zeros(256), where=denominator > 0)
    threshold = max(int(between.argmax()), 8)
    return (saturation > threshold) & (rgb.mean(2) > 15) & (rgb.min(2) < 245)


class Slide:
    def __init__(self, entry, cfg):
        import openslide
        from pathlib import Path
        stat = Path(entry["path"]).stat()
        if stat.st_size != entry["size"] or stat.st_mtime_ns != entry["mtime_ns"]:
            raise ValueError("Slide changed since prepare; create a new run")
        self.entry, self.cfg = entry, cfg
        self.handle = openslide.OpenSlide(entry["path"])
        self.width, self.height = self.handle.dimensions
        overrides = cfg.get("objective_overrides", {})
        mag = overrides.get(entry["slide_id"], self.handle.properties.get("openslide.objective-power"))
        if mag is None:
            self.close()
            raise ValueError(f"Missing objective power for {entry['slide_id']}; set objective_overrides")
        self.scale = float(mag) / 20.0
        if self.scale < 1:
            self.close()
            raise ValueError("Native resolution is below 20x; refusing artificial 20x upsampling")
        self.thumb = self.handle.get_thumbnail((cfg.get("thumbnail_size", 2048),) * 2).convert("RGB")
        self.mask = otsu_mask(self.thumb)

    def close(self):
        self.handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def bounds(self):
        return [0, 0, self.width, self.height]

    def read(self, box):
        x, y, w, h = map(int, box)
        if min(w, h) <= 0 or x < 0 or y < 0 or x+w > self.width or y+h > self.height:
            raise ValueError(f"Out-of-bounds level-0 region: {box}")
        level = self.handle.get_best_level_for_downsample(self.scale)
        down = self.handle.level_downsamples[level]
        image = self.handle.read_region((x, y), level, (math.ceil(w/down), math.ceil(h/down)))
        bg = Image.new("RGBA", image.size, "white")
        bg.alpha_composite(image)
        return bg.convert("RGB").resize((max(1, round(w/self.scale)), max(1, round(h/self.scale))),
                                         Image.Resampling.LANCZOS)

    def region_mask(self, box):
        x, y, w, h = box
        tw, th = self.thumb.size
        l, t = int(x/self.width*tw), int(y/self.height*th)
        r, b = max(l+1, math.ceil((x+w)/self.width*tw)), max(t+1, math.ceil((y+h)/self.height*th))
        image = self.thumb.crop((l, t, r, b))
        # Re-run Otsu inside a user ROI, as required by the experiment protocol.
        return otsu_mask(image) if box != self.bounds else self.mask

    def tiles(self, box, patch_size):
        mask = self.region_mask(box)
        x0, y0, width, height = box
        step = max(1, round(patch_size*self.scale))
        mh, mw = mask.shape
        for y in range(y0, y0+height, step):
            for x in range(x0, x0+width, step):
                w, h = min(step, x0+width-x), min(step, y0+height-y)
                l, t = int((x-x0)/width*mw), int((y-y0)/height*mh)
                r = max(l+1, math.ceil((x-x0+w)/width*mw))
                b = max(t+1, math.ceil((y-y0+h)/height*mh))
                fraction = float(mask[t:b, l:r].mean())
                if fraction >= self.cfg.get("min_tissue", 0.5):
                    yield {"slide_id": self.entry["slide_id"], "box": [x, y, w, h],
                           "tissue_fraction": fraction}, self.read([x, y, w, h])

