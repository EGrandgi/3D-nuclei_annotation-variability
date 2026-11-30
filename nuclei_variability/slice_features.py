"""Slice position / brightness categories of each nucleus."""
import os

import numpy as np
import pandas as pd

from .data_io import load_image_stack

# Thresholds used to categorise nuclei slices (see compute_slice_category)
BRIGHT_THRESHOLD = 50   # mean brightness above: 'bright'
DARK_THRESHOLD = 15     # mean brightness at or below: 'dark'
POSITION_WEIGHT = 0.5
BRIGHTNESS_WEIGHT = 0.5
THRESHOLD_WEIGHT = 0.5

ALL_IMAGES_COLUMNS = ['participant', 'image', 'Slice', 'X', 'Y', 'cluster', 'subcluster', 'cluster_init', 'experiment',
                      'Y_min', 'Y_max', 'X_min', 'X_max', 'mean_brightness',
                      'Slice_min', 'Slice_max', 'nb_slices',
                      'position_category', 'brightness_category', 'weighted_category', 'adjusted_category']



def compute_slice_category(row, brightness_bright_threshold, brightness_dark_threshold, position_weight, brightness_weight, threshold_weight):

    nb_slices = row['nb_slices']
    slice_min = row['Slice_min']
    slice_max = row['Slice_max']
    current_slice = row['Slice']
    brightness = row['mean_brightness']

    # position
    if nb_slices <= 4:
        position_category = 'middle'
    elif 5 <= nb_slices <= 6:
        if current_slice == slice_min or current_slice == slice_max:
            position_category = 'border'
        else:
            position_category = 'middle'
    elif nb_slices >= 7:
        if current_slice in [slice_min, slice_min + 1, slice_max - 1, slice_max]:
            position_category = 'border'
        else:
            position_category = 'middle'
        
    # brightness    
    if brightness > brightness_bright_threshold:
        brightness_category = 'bright'
    
    elif brightness <= brightness_dark_threshold:
        brightness_category = 'dark'
    
    else:
        brightness_category = 'intermediate'

    # weighted category
    # position_score = 1 if position_category == 'middle' else 0
    middle_slice = (slice_min + slice_max) / 2
    max_distance = middle_slice - slice_min
    distance_to_middle = abs(current_slice - middle_slice)
    position_score = 1 - (distance_to_middle / max_distance)

    # brightness_score = 1 if brightness_category == 'bright' else 0.5 if brightness_category == 'intermediate' else 0
    brightness_score = brightness / 255
    final_score = (position_weight * position_score) + (brightness_weight * brightness_score)
    weighted_category = 'middle' if final_score >= threshold_weight else 'border'

    # adjusted category
    if position_category == 'border' and brightness > brightness_bright_threshold:
        adjusted_category = 'middle'
    elif position_category == 'middle' and brightness <= brightness_dark_threshold:
        adjusted_category = 'border'
    else:
        adjusted_category = position_category

    return position_category, brightness_category, weighted_category, adjusted_category


def add_mean_brightness(clusters_df, img):
    """Add the bounding box (Y_min, Y_max, X_min, X_max) and the mean brightness of each nucleus slice
    (a nucleus = a cluster, in one slice) to the clicks of one image. `img` is the image stack."""

    clusters_df = clusters_df[[col for col in clusters_df.columns if col not in ['Y_max', 'X_max', 'Y_min', 'X_min', 'mean_brightness']]]

    # for each cluster and slice (ie. nucleus), get mean brightness
    df_ranges = pd.pivot_table(clusters_df, values=['Y', 'X'], index=['cluster', 'Slice'], aggfunc=['min', 'max'])
    df_ranges.columns = ['X_min', 'Y_min', 'X_max', 'Y_max']
    df_ranges['cluster'] = df_ranges.index.get_level_values(0)
    df_ranges['Slice'] = df_ranges.index.get_level_values(1)
    df_ranges = df_ranges[['cluster', 'Slice', 'Y_min', 'Y_max', 'X_min', 'X_max']]
    df_ranges = df_ranges.reset_index(drop=True)
    df_ranges['Y_max'] = [int(np.ceil(x)) for x in df_ranges['Y_max']]
    df_ranges['X_max'] = [int(np.ceil(x)) for x in df_ranges['X_max']]
    df_ranges['Y_min'] = [int(x) for x in df_ranges['Y_min']]
    df_ranges['X_min'] = [int(x) for x in df_ranges['X_min']]
    df_ranges['mean_brightness'] = [img[slice_idx, y_min:y_max, x_min:x_max].mean() for slice_idx, y_min, y_max, x_min, x_max in zip(df_ranges['Slice'], df_ranges['Y_min'], df_ranges['Y_max'], df_ranges['X_min'], df_ranges['X_max'])]
    return pd.merge(clusters_df, df_ranges, on=['cluster', 'Slice'], how='outer').reset_index(drop=True)


def add_slice_categories(clusters_df, brightness_bright_threshold=BRIGHT_THRESHOLD, brightness_dark_threshold=DARK_THRESHOLD,
                         position_weight=POSITION_WEIGHT, brightness_weight=BRIGHTNESS_WEIGHT, threshold_weight=THRESHOLD_WEIGHT):
    """Add Slice_min, Slice_max, nb_slices of each nucleus and its position / brightness / weighted / adjusted categories."""

    clusters_df['Slice_min'] = clusters_df.groupby('cluster')['Slice'].transform('min')
    clusters_df['Slice_max'] = clusters_df.groupby('cluster')['Slice'].transform('max')
    clusters_df['nb_slices'] = clusters_df['Slice_max'] - clusters_df['Slice_min'] + 1
    categories_list_all_rows = [compute_slice_category(clusters_df.loc[ind],
                                                    brightness_bright_threshold=brightness_bright_threshold,
                                                    brightness_dark_threshold=brightness_dark_threshold,
                                                    position_weight=position_weight,
                                                    brightness_weight=brightness_weight,
                                                    threshold_weight=threshold_weight) for ind in list(clusters_df.index)]

    clusters_df['position_category'] = [x[0] for x in categories_list_all_rows]
    clusters_df['brightness_category'] = [x[1] for x in categories_list_all_rows]
    clusters_df['weighted_category'] = [x[2] for x in categories_list_all_rows]
    clusters_df['adjusted_category'] = [x[3] for x in categories_list_all_rows]
    return clusters_df


def label_nuclei_slices(images, imgs_meta, images_dir, clustered_labels_dir, clustering_method='HDBSCAN'):
    """Add brightness and slice categories to the clustered clicks of each image.

    Reads <clustered_labels_dir>/<image>_Clusters_<method>.csv and overwrites it with the new columns, then saves all images
    together in <clustered_labels_dir>/all_images_Clusters_<method>.csv. Returns the table of all images.
    """

    clusters_df_parts = [pd.DataFrame(columns=ALL_IMAGES_COLUMNS)]

    for img_nb in images:

        clusters_df = pd.read_csv(os.path.join(clustered_labels_dir, f'{img_nb}_Clusters_{clustering_method}.csv'), sep=';')

        img, _ = load_image_stack(img_nb, imgs_meta, images_dir)
        clusters_df = add_mean_brightness(clusters_df, img)
        clusters_df = add_slice_categories(clusters_df)

        # save
        clusters_df.to_csv(os.path.join(clustered_labels_dir, f'{img_nb}_Clusters_{clustering_method}.csv'), index=False, sep=';')
        clusters_df_parts.append(clusters_df)

    clusters_df_all_images = pd.concat(clusters_df_parts, axis=0).reset_index(drop=True)
    clusters_df_all_images.to_csv(os.path.join(clustered_labels_dir, f'all_images_Clusters_{clustering_method}.csv'), index=False, sep=';')

    return clusters_df_all_images
