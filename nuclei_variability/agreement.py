"""Per-nucleus counts of annotators and % of agreement between participants."""
import pandas as pd


def build_nuclei_count_table(clusters_df_all_images):
    """Number of annotators of each experiment (columns XP1, XP2) that clicked each nucleus (cluster) in each slice."""

    df_nucl_analysis = pd.pivot_table(clusters_df_all_images, values=['participant'], index=['image', 'cluster', 'Slice', 'position_category', 'brightness_category', 'weighted_category', 'adjusted_category', 'mean_brightness'], columns='experiment', aggfunc='count')
    df_nucl_analysis.columns = ['XP1', 'XP2']

    df_nucl_analysis['image'] = df_nucl_analysis.index.get_level_values(0)
    df_nucl_analysis['cluster'] = df_nucl_analysis.index.get_level_values(1)
    df_nucl_analysis['Slice'] = df_nucl_analysis.index.get_level_values(2)
    df_nucl_analysis['position_category'] = df_nucl_analysis.index.get_level_values(3)
    df_nucl_analysis['brightness_category'] = df_nucl_analysis.index.get_level_values(4)
    df_nucl_analysis['weighted_category'] = df_nucl_analysis.index.get_level_values(5)
    df_nucl_analysis['adjusted_category'] = df_nucl_analysis.index.get_level_values(6)
    df_nucl_analysis['mean_brightness'] = df_nucl_analysis.index.get_level_values(7)
    df_nucl_analysis = df_nucl_analysis.reset_index(drop=True)
    df_nucl_analysis = df_nucl_analysis[['image', 'cluster', 'Slice', 'position_category', 'brightness_category', 'weighted_category', 'adjusted_category', 'mean_brightness', 'XP1', 'XP2']]
    df_nucl_analysis = df_nucl_analysis.sort_values(by=['image', 'cluster', 'Slice']).reset_index(drop=True).reset_index(drop=True)

    return df_nucl_analysis


def compute_nucleus_agreement(df_nucl_analysis, df_participants, nb_participants_XP1, nb_participants_XP2):
    """% of agreement (votes / number of participants of the image) of each nucleus slice, for each experiment.

    Outliers (cluster -1) and rows with more votes than `nb_participants_XP1` / `nb_participants_XP2` are dropped.
    """

    df_participants_count_by_img = pd.pivot_table(df_participants, values=['XP1', 'XP2'], index='image', aggfunc='sum')
    df_participants_count_by_img.columns = [f'{x}_participants' for x in df_participants_count_by_img.columns]
    df_global_agreement = pd.merge(df_nucl_analysis, df_participants_count_by_img, on='image', how='inner')
    df_global_agreement = df_global_agreement[df_global_agreement.cluster != -1]
    df_global_agreement = df_global_agreement[(df_global_agreement.XP1 <= nb_participants_XP1) & (df_global_agreement.XP2 <= nb_participants_XP2)].reset_index(drop=True)
    df_global_agreement['%_agreement_XP1'] = [vote / total for vote, total in zip(df_global_agreement.XP1, df_global_agreement.XP1_participants)]
    df_global_agreement['%_agreement_XP2'] = [vote / total for vote, total in zip(df_global_agreement.XP2, df_global_agreement.XP2_participants)]

    return df_global_agreement
