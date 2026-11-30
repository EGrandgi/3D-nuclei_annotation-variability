"""Paths, metadata and image loading helpers."""
import os

import pandas as pd
from skimage.io import imread


def ensure_dir(path):
    """Create `path` (and parents) if it does not exist, and return it."""
    os.makedirs(path, exist_ok=True)
    return path


def save_figure(fig, path_without_ext, formats=('png', 'html', 'svg')):
    """Save a plotly figure under `path_without_ext` in each requested format (png / svg: static image, html: interactive)."""
    for fmt in formats:
        if fmt == 'html':
            fig.write_html(f'{path_without_ext}.html')
        else:
            fig.write_image(f'{path_without_ext}.{fmt}')


def load_images_metadata(csv_dir):
    """Read images_metadata.csv from `csv_dir`."""
    return pd.read_csv(os.path.join(csv_dir, 'images_metadata.csv'), sep=';')


def select_images(imgs_meta):
    """Return the image ids kept for experiment 1, experiment 2, and both (as lists)."""
    images_XP1 = list(imgs_meta[imgs_meta.keep_ind == 1].image)
    images_XP2 = list(imgs_meta[imgs_meta.keep_vs == 1].image)
    images_both = list(imgs_meta[(imgs_meta.keep_ind == 1) & (imgs_meta.keep_vs == 1)].image)
    return images_XP1, images_XP2, images_both


def load_image_stack(img_nb, imgs_meta, images_dir):
    """Read image `img_nb` and crop it to its annotated slices.

    Returns (stack cropped to [first_slice, last_slice], original_size), both from imgs_meta.
    """
    img = imread(os.path.join(images_dir, f'{img_nb}.tif'))
    first_slice = imgs_meta[imgs_meta.image == img_nb][['first_slice']].values[0][0]
    last_slice = imgs_meta[imgs_meta.image == img_nb][['last_slice']].values[0][0]
    original_size = imgs_meta[imgs_meta.image == img_nb][['original_size']].values[0][0]
    return img[first_slice:last_slice+1], original_size
