"""Array-only image reduction before bounded spectrogram reconstruction."""
import math
import numpy as np


WORKING_PIXELS = 1_000_000


def working_shape(height, width, *, row_scale=1., max_rows=None):
    """Halve both axes until the working image and legacy FFT fit."""
    while True:
        rows = math.ceil((height-1)*row_scale)+1
        if (max_rows is None or rows <= max_rows) and rows*width <= WORKING_PIXELS:
            return height, width
        reduced = max(2, (height+1)//2), max(2, (width+1)//2)
        if reduced == (height, width):
            raise ValueError('spectrogram_budget')
        height, width = reduced


def halve_image(image):
    """Average each 2x2 block, including partial blocks along odd edges."""
    height, width = image.shape[:2]
    yy = np.arange(0, height, 2 if height > 2 else 1)
    xx = np.arange(0, width, 2 if width > 2 else 1)
    counts = np.diff(np.append(yy, height))[:, None]*np.diff(np.append(xx, width))[None, :]
    if image.ndim == 3:
        counts = counts[:, :, None]
    sums = np.add.reduceat(np.add.reduceat(image.astype(np.uint16), yy, axis=0), xx, axis=1)
    return np.rint(sums/counts).astype(np.uint8)


def reduce_image(image, *, row_scale=1., max_rows=None):
    """Keep ordinary images untouched and reduce oversized arrays in memory."""
    shape = working_shape(*image.shape[:2], row_scale=row_scale, max_rows=max_rows)
    while image.shape[:2] != shape:
        image = halve_image(image)
    return image


def sampling_metadata(original, working):
    if tuple(original) == tuple(working):
        return {}
    return dict(image_sampling=dict(input_shape=list(original), working_shape=list(working),
                                    policy='halve-area-average-v1'))
