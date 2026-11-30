"""3D clustering of annotations (HDBSCAN) and per-slice constraints."""
import os

import hdbscan
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .data_io import ensure_dir

# A 3D cluster whose mean number of clicks per slice is below this value has its points re-assigned to nearby clusters
MIN_MEAN_CLICKS_PER_SLICE = 4


def enforce_slice_constraints(df_clustered, max_annotations_per_slice, min_cluster_size, min_samples):
    """Split 3D clusters that have more clicks in a slice than there are participants.

    For each 3D cluster, every slice holding more than `max_annotations_per_slice` points is re-clustered in 2D (HDBSCAN on X, Y)
    into sub-clusters (column `subcluster`, -1 = noise). Sub-cluster ids are then propagated slice by slice by matching each
    sub-cluster centroid to the closest centroid of the previous slice, so that a sub-cluster keeps the same id across slices.
    """

    cluster_dfs = [pd.DataFrame(columns=df_clustered.columns)]

    for cluster_id in np.unique(df_clustered['cluster']):

        centroids_list = []
        slice_dfs = [pd.DataFrame(columns=df_clustered.columns)]

        df_cluster = df_clustered[df_clustered['cluster'] == cluster_id]
        all_slice_nums = np.unique(df_cluster['Slice'])

        for slice_value in all_slice_nums:

            df_slice = df_cluster[df_cluster['Slice'] == slice_value]

            if len(df_slice) > max_annotations_per_slice:
                clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, max_cluster_size=max_annotations_per_slice, metric='euclidean')
                subcluster_labels = clusterer.fit_predict(df_slice[['X', 'Y']].values)
                df_slice['subcluster'] = subcluster_labels
            else:
                df_slice['subcluster'] = 0

            slice_dfs.append(df_slice)
            centroids_df = df_slice.pivot_table(index='subcluster', values=['Y', 'X'], aggfunc='mean')[['Y', 'X']]
            centroids_df['subcluster'] = centroids_df.index.get_level_values(0)
            centroids_df = centroids_df.reset_index(drop=True)
            centroids_list.append(centroids_df)

        # Once all slices have been processed, merge the centroids
        df_cluster_slices = pd.concat(slice_dfs, axis=0)
        df_cluster_slices = df_cluster_slices.sort_values(by=['Slice', 'subcluster'])
        df_cluster_slices.subcluster = df_cluster_slices.subcluster.astype(int)

        relabeled_dfs = [pd.DataFrame(columns=df_clustered.columns)]

        # check if next step needed
        if len(np.unique(df_cluster_slices['subcluster'])) > 1:

            # first slice: reference centroid(s)
            reference_centroids = centroids_list[0]
            reference_centroids.subcluster = [f'{int(x)}' for x in reference_centroids.subcluster]
            reference_centroids_arr = reference_centroids[['Y', 'X']].values

            df_slice = df_cluster_slices[df_cluster_slices.Slice == all_slice_nums[0]]
            df_slice['subcluster'] = [int(x) for x in df_slice['subcluster']]
            relabeled_dfs.append(df_slice)


            for slice_id, slice_value in enumerate(all_slice_nums[1:]):

                df_slice = df_cluster_slices[df_cluster_slices.Slice == slice_value]
                df_slice["subcluster"] = df_slice["subcluster"].astype(int)

                # get centroids of the current slice
                centroids_to_test = centroids_list[slice_id + 1].sort_values(by='subcluster')
                centroids_to_test_old_names = list(centroids_to_test.subcluster)
                centroids_to_test_arr = centroids_to_test[['Y', 'X']].values

                # calculate distances and rename clusters
                distances = cdist(reference_centroids_arr, centroids_to_test_arr)

                if len(reference_centroids) == 1 and len(centroids_to_test) > 1:
                    closest = np.argmin(distances)
                    closest_ref_cluster = centroids_to_test_old_names.copy()
                    closest_ref_cluster[closest] = int(reference_centroids.subcluster.values[0])
                    replace_mapping = dict(zip(centroids_to_test_old_names, closest_ref_cluster))
                    df_slice['subcluster'] = df_slice['subcluster'].map(lambda x: replace_mapping.get(x, x))

                else:
                    closest_ref_cluster = [list(reference_centroids.subcluster)[ind_] for ind_ in list(np.argmin(distances, axis=0))]
                    replace_mapping = dict(zip(centroids_to_test_old_names, closest_ref_cluster))
                    df_slice['subcluster'] = df_slice['subcluster'].map(lambda x: replace_mapping.get(x, x))

                df_slice['subcluster'] = df_slice['subcluster'].astype(int)

                # update reference centroids
                reference_centroids = centroids_list[slice_id + 1]
                replace_mapping_centroids_df = dict(zip([int(x) for x in centroids_to_test_old_names],
                                                        [int(x) for x in closest_ref_cluster]))
                reference_centroids['subcluster'] = reference_centroids['subcluster'].map(lambda x: replace_mapping_centroids_df.get(x, x))
                reference_centroids_arr = reference_centroids[['Y', 'X']].values

                relabeled_dfs.append(df_slice)

        else:
            relabeled_dfs.append(df_cluster_slices)

        cluster_dfs.append(pd.concat(relabeled_dfs, axis=0))

    return pd.concat(cluster_dfs, axis=0)


def check_outliers(df_image, outliers_ixs, outliers_min_dist):
    """Re-assign outlier points to the closest cluster of the same slice, if one is closer than `outliers_min_dist`.

    `df_image` is modified in place (columns `cluster` and `cluster_init`) and returned.
    The result depends on the order of `outliers_ixs`: a re-assigned point immediately becomes a valid
    target (cluster_init != -1) for the outliers processed after it.
    """

    for ix in outliers_ixs:
        Z_tmp, Y_tmp, X_tmp = df_image.loc[ix][['Slice', 'Y', 'X']]
        df_to_compare = df_image[(df_image.Slice == Z_tmp) & (df_image.cluster_init != -1)]  #init
        to_compare_arr = df_to_compare[['Y', 'X']].values.astype(np.float64)
        distances = cdist(to_compare_arr, np.array([[Y_tmp, X_tmp]]))
        min_ = np.min(distances)
        if min_ < outliers_min_dist:
            closest = np.argmin(distances)
            closest_cluster = df_to_compare.iloc[closest]['cluster']
            df_image.loc[ix, 'cluster'] = closest_cluster
            df_image.loc[ix, 'cluster_init'] = int(closest_cluster)

    return df_image


def _load_image_points(expe, img_nb, df_points, XP1_path, XP2_path, clustered_labels_dir, clustering_method):
    """Points of one image: from `df_points` for experiment 1 or 2, or both experiments' clustered files merged otherwise."""

    if expe not in [1, 2]:

        clusters_df_XP1 = pd.read_csv(os.path.join(XP1_path, clustered_labels_dir, f'{img_nb}_Clusters_{clustering_method}.csv'), sep=';')
        clusters_df_XP2 = pd.read_csv(os.path.join(XP2_path, clustered_labels_dir, f'{img_nb}_Clusters_{clustering_method}.csv'), sep=';')
        clusters_df_XP1['experiment'] = 'XP1'
        clusters_df_XP2['experiment'] = 'XP2'
        return pd.concat([clusters_df_XP1, clusters_df_XP2], axis=0)

    return df_points[df_points['image'] == img_nb]


def _count_participants(df_participants, img_nb, expe):
    """Number of annotators of an image: in one experiment (expe = 1 or 2), or in both added together otherwise."""

    if expe in [1, 2]:
        return len(df_participants[(df_participants.image == img_nb) & (df_participants[f'XP{expe}'] == 1)])

    nb_participants_XP1 = len(df_participants[(df_participants.image == img_nb) & (df_participants.XP1 == 1)])
    nb_participants_XP2 = len(df_participants[(df_participants.image == img_nb) & (df_participants.XP2 == 1)])
    return nb_participants_XP1 + nb_participants_XP2


def _cluster_image(df_image, nb_participants, min_cluster_size, min_samples, outliers_min_dist):
    """3D HDBSCAN clustering (X, Y, Slice) of one image's points, followed by the post-processing steps:
    per-slice constraints, re-assignment of outliers, and relabelling of the final clusters (-1 = outlier)."""

    XY = df_image[['X', 'Y']].values
    Z = df_image['Slice'].values.reshape(-1, 1)
    data_for_clustering = np.hstack([XY, Z])
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric='euclidean')
    df_image['cluster'] = clusterer.fit_predict(data_for_clustering)

    # fix potential clustering issues
    df_image['cluster'] = df_image['cluster'].astype(str)

    df_image = enforce_slice_constraints(df_image,
                                        max_annotations_per_slice=nb_participants,
                                        min_cluster_size=min_cluster_size,
                                        min_samples=min_samples)

    df_image['cluster_init'] = df_image['cluster'].astype(int)
    df_image = df_image.sort_values(by='cluster').reset_index(drop=True)

    # outliers labelled -1
    outliers_ixs = list(df_image[(df_image.cluster_init == -1) | (df_image.subcluster == -1)].index)
    if len(outliers_ixs) > 0:
        df_image = check_outliers(df_image=df_image, outliers_ixs=outliers_ixs, outliers_min_dist=outliers_min_dist)

    # outliers: clusters with too few points
    df_image_pivot = df_image.pivot_table(index='cluster', values='Slice', aggfunc=['count', 'min', 'max'], fill_value=0)
    df_image_pivot['cluster'] = df_image_pivot.index
    df_image_pivot.columns = ['count', 'min', 'max', 'cluster']
    df_image_pivot = df_image_pivot.sort_values(by='count').reset_index(drop=True)
    df_image_pivot['nb_slices'] = [max_ - min_ + 1 for min_, max_ in zip(df_image_pivot['min'], df_image_pivot['max'])]
    df_image_pivot['to_check'] = [count == 1 or count / nb_slices < MIN_MEAN_CLICKS_PER_SLICE for nb_slices, count in zip(df_image_pivot['nb_slices'], df_image_pivot['count'])]
    clusters_to_check = list(df_image_pivot[df_image_pivot.to_check].cluster)
    outliers_ixs = list(df_image[df_image.cluster.isin(clusters_to_check)].index)
    if len(outliers_ixs) > 0:
        df_image = check_outliers(df_image=df_image, outliers_ixs=outliers_ixs, outliers_min_dist=outliers_min_dist)

    df_image['cluster_init'] = df_image['cluster_init'].astype(int)
    df_image['cluster'] = df_image['cluster'].astype(int)

    df_image['cluster'] = [f'{int(c)}_{int(s)}' for c, s in zip(df_image['cluster_init'], df_image['subcluster'])]
    df_image['cluster'] = ['-1' if '-1_' in x else x for x in df_image['cluster']]
    unique_clusters = list(np.unique(df_image['cluster']))
    unique_clusters = [c for c in unique_clusters if c != '-1']
    cluster_mapping = {old_name: str(new_name) for new_name, old_name in enumerate(unique_clusters)}
    cluster_mapping['-1'] = '-1'
    df_image['cluster'] = df_image['cluster'].map(cluster_mapping)

    # final processing
    df_image['cluster'] = df_image['cluster'].astype(int)
    return df_image.sort_values(by='cluster').reset_index(drop=True)


def compute_clusters(expe, expe_path, XP1_path, XP2_path, images_to_keep, df_points, df_participants, clustering_method='HDBSCAN', min_cluster_size=4, min_samples=None, outliers_min_dist=8):
    """Cluster the annotations of each image and save them to <expe_path>/clustered_labels/<image>_Clusters_HDBSCAN.csv.

    expe: 1 or 2 (points taken from `df_points`), or any other value to cluster both experiments together
    (the per-experiment clustered files found in XP1_path / XP2_path are merged; `df_points` is then unused).
    """

    clustered_labels_dir = 'clustered_labels'
    ensure_dir(os.path.join(expe_path, clustered_labels_dir))

    for img_nb in images_to_keep:

        df_image = _load_image_points(expe, img_nb, df_points, XP1_path, XP2_path, clustered_labels_dir, clustering_method)
        nb_participants = _count_participants(df_participants, img_nb, expe)
        df_image = _cluster_image(df_image, nb_participants, min_cluster_size, min_samples, outliers_min_dist)

        df_image.to_csv(os.path.join(expe_path, clustered_labels_dir, f'{img_nb}_Clusters_HDBSCAN.csv'), index=False, sep=';')
