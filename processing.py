
"""
Experts annotation experiment analysis

Runs the whole analysis of the expert annotations, from the raw Fiji point files to the agreement figures and statistics.
Run from the repository root:  python processing.py   (the cells can also be run one by one: `# %%` markers)

Inputs (see README.md):

data/images/<ImageID>.tif                        3D stacks (plus 1 white rectangle for some images)
data/csv/images_metadata.csv                     one row per image (slices to keep, crop rectangle, slice order in experiment 1, ...)
data/labels/experiment_<1|2>/raw_labels/<Participant>_<ImageID>.csv
                                                 Fiji multi-point exports (columns: ' ', X, Y, Slice or Ch), 1 file per participant and image

Outputs (all written under data/):

csv/                                             participants, nuclei counts, agreement by nucleus
labels/experiment_<1|2>/usable_labels/           cleaned labels (nuclei inside the image, duplicates removed)
labels/*/clustered_labels/                       HDBSCAN clusters (3D nuclei) of each image, then slice categories
plots/                                           nuclei counts, 2D / 3D cluster views, agreement by category, with statistics (.txt)

The code is in the nuclei_variability package; this script only chains the steps.
"""
import os
import pandas as pd
import numpy as np

import plotly.colors as pc

from nuclei_variability.config import NAME_XP1, NAME_XP2
from nuclei_variability.data_io import ensure_dir, load_images_metadata, select_images, save_figure
from nuclei_variability.labels import get_participants_images, get_nucl_count, get_usable_labels_df
from nuclei_variability.clustering import compute_clusters
from nuclei_variability.slice_features import label_nuclei_slices
from nuclei_variability.agreement import build_nuclei_count_table, compute_nucleus_agreement
from nuclei_variability.stats import pval_stars, run_group_tests, std_and_sem, write_tests_report, write_sem_report
from nuclei_variability.plotting.agreement import plot_agreement_bars, plot_smoothed_agreement_vs_brightness
from nuclei_variability.plotting.counts import (plot_nucl_count_per_image_per_participant_both_experiments,
                                                get_agg_plot_values, plot_agg_nucl_count_per_image)
from nuclei_variability.plotting.clusters import plot_clusters

# %%
data_dir = 'data'
labels_dir = 'labels'
XP1_path = os.path.join(data_dir, labels_dir, 'experiment_1')
XP2_path = os.path.join(data_dir, labels_dir, 'experiment_2')
raw_labels_dir = 'raw_labels'
usable_labels_dir = 'usable_labels'
csv_dir = os.path.join(data_dir, 'csv')
plots_dir = os.path.join(data_dir, 'plots')
images_dir = os.path.join(data_dir, 'images')

ensure_dir(os.path.join(XP1_path, usable_labels_dir))
ensure_dir(os.path.join(XP2_path, usable_labels_dir))
ensure_dir(csv_dir)
ensure_dir(plots_dir)

# %% [markdown]
# # Data processing: get participants list for each experiment

# %%

# %%
df_participants_images_XP1 = get_participants_images(XP1_path)
df_participants_images_XP2 = get_participants_images(XP2_path)

# merge and save
df_participants_images = pd.merge(df_participants_images_XP1, df_participants_images_XP2, on=['participant', 'image'], how='outer').fillna(0)
df_participants_images['XP1'] = df_participants_images['XP1'].astype(int)
df_participants_images['XP2'] = df_participants_images['XP2'].astype(int)
df_participants_images = df_participants_images.sort_values(['participant', 'image']).reset_index(drop=True)
df_participants_images.to_csv(os.path.join(csv_dir, 'participants.csv'), index=False, sep=';')

# %% [markdown]
# # Data processing: counting the number of nuclei

# %%
# images_metadata
imgs_meta = load_images_metadata(csv_dir)
imgs_meta

# %%

# %%
df_nucl_count_XP1 = get_nucl_count(expe=1, XP_path=XP1_path, imgs_meta=imgs_meta, raw_labels_dir='raw_labels', usable_labels_dir = 'usable_labels', lag=5)
df_nucl_count_XP2 = get_nucl_count(expe=2, XP_path=XP2_path, imgs_meta=imgs_meta, raw_labels_dir='raw_labels', usable_labels_dir = 'usable_labels', lag=5)

# %%
# merge 
df_nucl_count = pd.merge(df_nucl_count_XP1, df_nucl_count_XP2, on=['participant', 'image', 'slice'], how='outer', suffixes=('_XP1', '_XP2'))
df_nucl_count = df_nucl_count.sort_values(by=['participant', 'image', 'slice']).reset_index(drop=True)
df_nucl_count.to_csv(os.path.join(csv_dir, 'nucl_count_experiment_1_experiment_2.csv'), index=False, sep=';')

# %% [markdown]
# ## Count by image

# %%
# participants and colors
df_participants = pd.read_csv(os.path.join(csv_dir, 'participants.csv'), sep=';')
df_participants['image'] = df_participants['image'].astype(int)
df_participants = df_participants.sort_values(by=['participant', 'image']).reset_index(drop=True)
participants_XP1 = np.unique(list(df_participants[df_participants.XP1 == 1].participant))
participants_XP1.sort()
participants_XP2 = np.unique(list(df_participants[df_participants.XP2 == 1].participant))
participants_XP2.sort()

# %%
# define a colour palette without hardcoding the colours: WITHOUT df_colors
# one colour per participant, and the same colour for the same participant across experiments
# colors in HEX
all_participants = np.unique(list(df_participants.participant))
participant_colors = {participant: color for participant, color in zip(all_participants, pc.qualitative.Plotly)}

# %%
df_nucl_count = pd.read_csv(os.path.join(csv_dir, 'nucl_count_experiment_1_experiment_2.csv'), sep=';')
imgs_meta = load_images_metadata(csv_dir)
images_XP1, images_XP2, _ = select_images(imgs_meta)

# %%
df_sum_nucl = pd.pivot_table(df_nucl_count, values=['nb_nuclei_XP1', 'nb_nuclei_XP2'], index=['participant', 'image'], aggfunc='sum')  # sum or mean
df_sum_nucl['participant'] = df_sum_nucl.index.get_level_values(0)
df_sum_nucl['image'] = df_sum_nucl.index.get_level_values(1)
df_sum_nucl = df_sum_nucl.reset_index(drop=True)
df_sum_nucl = df_sum_nucl[['participant', 'image', 'nb_nuclei_XP1', 'nb_nuclei_XP2']]

participants_all = [x for x in list(df_participants.participant) if 'color' not in x]
participants_all.sort()
images = np.unique(df_sum_nucl['image'])

for p in participants_all:
    for img_nb in images:
        if len(df_sum_nucl[(df_sum_nucl.participant == p) & (df_sum_nucl.image == img_nb)]) <= 0:
            df_sum_nucl = pd.concat([df_sum_nucl, pd.DataFrame({'participant': [p], 'image': [img_nb], 'nb_nuclei_XP1': [0], 'nb_nuclei_XP2': [0]})], ignore_index=True)

df_sum_nucl = df_sum_nucl.sort_values(by=['participant', 'image']).reset_index(drop=True)

df_sum_nucl.to_csv(os.path.join(csv_dir, 'nucl_count_experiment_1_experiment_2_aggregated.csv'), index=False, sep=';')

# %% [markdown]
# ## Dot plot: nb annot / image / participants

# %%
plot_subdir = 'simple_nuclei_count'
ensure_dir(os.path.join(plots_dir, plot_subdir))

# %%

# %%
# define a function that executes the plotting function for both experiments

# %%
plot_nucl_count_per_image_per_participant_both_experiments(df_sum_nucl, participants_XP1, participants_XP2, participant_colors, plots_dir, plot_subdir)

# %% [markdown]
# ## Expe 1 vs. Expe 2 - Mean and CV across participants

# %%
# # remove images 1 and 4 (not usable)
df_sum_nucl_vs = df_sum_nucl.copy()
df_sum_nucl_vs = df_sum_nucl_vs[~df_sum_nucl_vs.image.isin([1, 4])]

plot_subdir = 'simple_nuclei_count'
ensure_dir(os.path.join(plots_dir, plot_subdir))

# %%


# %%
metric = 'mean'
x_values, y1_values, y2_values = get_agg_plot_values(df_sum_nucl_vs, metric=metric)
plot_agg_nucl_count_per_image(x_values, y1_values, y2_values, metric=metric, plots_dir=plots_dir, plot_subdir=plot_subdir, display=False)

metric = 'cv'
x_values, y1_values, y2_values = get_agg_plot_values(df_sum_nucl_vs, metric=metric)
plot_agg_nucl_count_per_image(x_values, y1_values, y2_values, metric=metric, plots_dir=plots_dir, plot_subdir=plot_subdir, display=True)

# %% [markdown]
# # By nucleus: clustering + for each nucleus, identify border and central slices 

# %%

# %%
df_annot_all_XP1 = get_usable_labels_df(XP1_path)
df_annot_all_XP2 = get_usable_labels_df(XP2_path)

# %% [markdown]
# ## HDBSCAN Clustering - participants & slices

# %% [markdown]
# ## Compute clusters for each experiment 

# %%




# %%
order = ['Participant-I', 'Participant-J', 'Participant-B', 'Participant-C', 'Participant-E', 'Participant-K', 'Participant-G', 'Participant-D', 'Participant-F', 'Participant-A', 'Participant-H']    

clustering_method = 'HDBSCAN'

expe = 1
expe_path = XP1_path if expe == 1 else XP2_path
images_to_keep = [x for x in images_XP1 if x != 1] if expe == 1 else images_XP2

df_annot_all = pd.read_csv(os.path.join(expe_path, 'usable_labels_all.csv'), sep=';')
df_annot_all['participant'] = pd.Categorical(df_annot_all['participant'], categories=order, ordered=True)
df_annot_all = df_annot_all.sort_values(by=['participant', 'image', 'Slice']).reset_index(drop=True)

compute_clusters(expe=expe,
                 expe_path=expe_path,
                 XP1_path=XP1_path,
                 XP2_path=XP2_path,
                 images_to_keep=images_to_keep,
                 df_points = df_annot_all,
                 df_participants=df_participants,
                 clustering_method=clustering_method,
                 min_cluster_size=4,
                 min_samples=None,
                 outliers_min_dist=8)

expe = 2
expe_path = XP1_path if expe == 1 else XP2_path
images_to_keep = [x for x in images_XP1 if x != 1] if expe == 1 else images_XP2

df_annot_all = pd.read_csv(os.path.join(expe_path, 'usable_labels_all.csv'), sep=';')
df_annot_all['participant'] = pd.Categorical(df_annot_all['participant'], categories=order, ordered=True)
df_annot_all = df_annot_all.sort_values(by=['participant', 'image', 'Slice']).reset_index(drop=True)

compute_clusters(expe=expe,
                 expe_path=expe_path,
                 XP1_path=XP1_path,
                 XP2_path=XP2_path,                 
                 images_to_keep=images_to_keep,
                 df_points = df_annot_all,
                 df_participants=df_participants,
                 clustering_method=clustering_method,
                 min_cluster_size=4,
                 min_samples=None,
                 outliers_min_dist=8)



# %% [markdown]
# ## Plot clusters for each experiment

# %%


# %%
clustering_method = 'HDBSCAN'

expe = 2
expe_path = XP1_path if expe == 1 else XP2_path
expe_name = NAME_XP1 if expe == 1 else NAME_XP2
images_to_keep = [x for x in images_XP1 if x != 1] if expe == 1 else images_XP2

plot_clusters(expe=expe,
              expe_path=expe_path,
              expe_name=expe_name,
              plots_dir=plots_dir,
              images_dir=images_dir,
              images_to_keep=images_to_keep,
              imgs_meta=imgs_meta,
              clustering_method=clustering_method)

# %% [markdown]
# ## Merge annotations for XP1 and XP2 - HDBSCAN

# %%
clustering_method = 'HDBSCAN'

clustered_labels_dir_all = ensure_dir(os.path.join(data_dir, labels_dir, 'both_experiments'))

# %%
compute_clusters(expe='both',
                 expe_path=clustered_labels_dir_all,
                 XP1_path=XP1_path,
                 XP2_path=XP2_path,
                 images_to_keep=images_XP2,
                 df_points=None,
                 df_participants=df_participants,
                 clustering_method=clustering_method,
                 min_cluster_size=8,
                 min_samples=None,
                 outliers_min_dist=8)

# %% [markdown]
# ## Plot merged clusters

# %%
expe_path = os.path.join(data_dir, labels_dir, 'both_experiments')
expe = 'both'
expe_name = 'Both experiments'
images_to_keep = images_XP2

plot_clusters(expe=expe,
              expe_path=expe_path,
              expe_name=expe_name,
              plots_dir=plots_dir,
              images_dir=images_dir,
              images_to_keep=images_to_keep,
              imgs_meta=imgs_meta,
              clustering_method=clustering_method)


# %% [markdown]
# ## Label nuclei slices

# %% [markdown]
# ### Classification: position, brightness, weighted

# %%
clustered_labels_dir_all = os.path.join(data_dir, labels_dir, 'both_experiments', 'clustered_labels')
clustering_method = 'HDBSCAN'

clusters_df_all_images = label_nuclei_slices(images_XP2, imgs_meta, images_dir, clustered_labels_dir_all, clustering_method)

# %% [markdown]
# ### Data processing

# %%
clusters_df_all_images = pd.read_csv(os.path.join(clustered_labels_dir_all, f'all_images_Clusters_{clustering_method}.csv'), sep=';').drop_duplicates().reset_index(drop=True)
df_nucl_analysis = build_nuclei_count_table(clusters_df_all_images)
df_nucl_analysis.to_csv(os.path.join(clustered_labels_dir_all, f'all_images_Nuclei_count_{clustering_method}.csv'), index=False, sep=';')

# %% [markdown]
# ## Calculate indicators for nuclei of border and central slices (indiv nucl & global)

# %%
display_SEM = True
display_stars = True

# %% [markdown]
# ### Data processing

# %%
plot_subdir = os.path.join('agreement_by_category')
ensure_dir(os.path.join(plots_dir, plot_subdir))

brightness_subdir = os.path.join('by_brightness')
ensure_dir(os.path.join(plots_dir, plot_subdir, brightness_subdir))

position_subdir = os.path.join('by_position')
ensure_dir(os.path.join(plots_dir, plot_subdir, position_subdir))

# %%
df_global_agreement = pd.read_csv(os.path.join(clustered_labels_dir_all, f'all_images_Nuclei_count_{clustering_method}.csv'), sep=';')
nb_participants_XP1 = len(participants_XP1)
nb_participants_XP2 = len(participants_XP2)
df_global_agreement = compute_nucleus_agreement(df_global_agreement, df_participants, nb_participants_XP1, nb_participants_XP2)
df_global_agreement.to_csv(os.path.join(csv_dir, f'agreement_by_nucleus_{clustering_method}.csv'), index=False, sep=';')

# %% [markdown]
# ### Border vs. middle slices

# %%
classif_method = 'adjusted_category'  # position_category, weighted_category, adjusted_category

df_middle_slices_agreement = df_global_agreement[df_global_agreement[classif_method]=='middle']
df_border_slices_agreement = df_global_agreement[df_global_agreement[classif_method]=='border']

print(f'----------- using {classif_method} -----------')
print(f'{len(df_middle_slices_agreement)} middle slices')
print(f'{len(df_border_slices_agreement)} border slices')

position_dfs = [df_middle_slices_agreement, df_border_slices_agreement]

# %% [markdown]
# #### Nucleus-level - Assess variability between XP1 and XP2 for each category: middle, border

# %% [markdown]
# ##### Statistical tests

# %%
position_tests = [run_group_tests([df_middle_slices_agreement['%_agreement_XP1'], df_middle_slices_agreement['%_agreement_XP2']], '(middle slices) Expe 1 vs. Expe 2'),
                  run_group_tests([df_border_slices_agreement['%_agreement_XP1'], df_border_slices_agreement['%_agreement_XP2']], '(border slices) Expe 1 vs. Expe 2')]
for test in position_tests:
    print(test.anova_text)
    print(test.kruskal_text)

# Save the tests results to a text file
write_tests_report(os.path.join(plots_dir, plot_subdir, position_subdir, f'tests_agreement_XP1_vs_XP2_middle_vs_border_slices_{classif_method}_test_stats_nucleus_level.txt'),
                   header=f"Comparing % agreement in annotations between XP1 and XP2 \nCategorization method: {classif_method}\n"
                          "Is not the most relevant to check if the bar plots differences in agreement_XP1_vs_XP2_middle_vs_border_slices plots are significant, because these tests are performed on the whole nuclei dataset, whereas the means calculated for the plots are aggregated scores giving each image the same weight\n\n",
                   results=position_tests)

# %% [markdown]
# ##### SEM

# %%
position_names = ['Middle slices', 'Border slices']
position_sem_entries = [(f'{xp} - {name}', *std_and_sem(df, f'%_agreement_{xp}')) for xp in ('XP1', 'XP2') for name, df in zip(position_names, position_dfs)]

write_sem_report(os.path.join(plots_dir, plot_subdir, position_subdir, f'SEM_agreement_XP1_vs_XP2_middle_vs_border_slices_{classif_method}_nucleus_level.txt'),
                 header=f"Comparing % agreement in annotations between XP1 and XP2 \nCategorization method: {classif_method}\nNucleus level\n",
                 entries=position_sem_entries)

# %% [markdown]
# ##### Plot

# %%
means_xp1 = [df[['%_agreement_XP1']].mean().values[0] for df in position_dfs]
means_xp2 = [df[['%_agreement_XP2']].mean().values[0] for df in position_dfs]

fig = plot_agreement_bars(category_labels=position_names,
                          means_xp1=means_xp1,
                          means_xp2=means_xp2,
                          sems_xp1=[entry[2] for entry in position_sem_entries[:len(position_dfs)]],
                          sems_xp2=[entry[2] for entry in position_sem_entries[len(position_dfs):]],
                          stars=[pval_stars(test.kruskal_p) for test in position_tests],  # p-values: significance markers
                          title="% of agreement for middle and border slices",
                          y_range=[20, 105],
                          display_SEM=display_SEM,
                          display_stars=display_stars)

save_figure(fig, os.path.join(plots_dir, plot_subdir, position_subdir, f'agreement_middle_vs_border_slices_{classif_method}_nucleus_level'))

fig.show()

# %% [markdown]
# #### Nucleus-level - Assess variability between the 2 categories for each experiment

# %% [markdown]
# ##### Statistical tests

# %%
position_vs_tests = [run_group_tests([df_middle_slices_agreement['%_agreement_XP1'], df_border_slices_agreement['%_agreement_XP1']], '(Expe 1) middle vs. border'),
                     run_group_tests([df_middle_slices_agreement['%_agreement_XP2'], df_border_slices_agreement['%_agreement_XP2']], '(Expe 2) middle vs. border')]
for test in position_vs_tests:
    print(test.anova_text)
    print(test.kruskal_text)

# %% [markdown]
# ### Brightness

# %%
df_dark_slices_agreement = df_global_agreement[df_global_agreement['brightness_category']=='dark']
df_intermediate_bright_slices_agreement = df_global_agreement[df_global_agreement['brightness_category']=='intermediate']
df_bright_slices_agreement = df_global_agreement[df_global_agreement['brightness_category']=='bright']

print(f'----------- using brightness classif  -----------')
print(f'{len(df_dark_slices_agreement)} dark slices')
print(f'{len(df_intermediate_bright_slices_agreement)} intermediate slices')
print(f'{len(df_bright_slices_agreement)} bright slices')

brightness_dfs = [df_dark_slices_agreement, df_intermediate_bright_slices_agreement, df_bright_slices_agreement]

# %% [markdown]
# #### Nucleus-level - Assess variability between XP1 and XP2 for each category: dark, intermediate, bright

# %% [markdown]
# ##### Statistical tests

# %%
brightness_tests = [run_group_tests([df_dark_slices_agreement['%_agreement_XP1'], df_dark_slices_agreement['%_agreement_XP2']], '(dark slices) Expe 1 vs. Expe 2'),
                    run_group_tests([df_intermediate_bright_slices_agreement['%_agreement_XP1'], df_intermediate_bright_slices_agreement['%_agreement_XP2']], '(intermediate bright slices) Expe 1 vs. Expe 2'),
                    run_group_tests([df_bright_slices_agreement['%_agreement_XP1'], df_bright_slices_agreement['%_agreement_XP2']], '(bright slices) Expe 1 vs. Expe 2')]
for test in brightness_tests:
    print(test.anova_text)
    print(test.kruskal_text)

# save tests statistics in a text file
write_tests_report(os.path.join(plots_dir, plot_subdir, brightness_subdir, 'tests_agreement_dark_vs_bright_slices_nucleus_level.txt'),
                   header="Comparing % agreement in annotations between XP1 and XP2\nNucleus-level\n",
                   results=brightness_tests)

# %% [markdown]
# ##### SEM

# %%
brightness_names = ['Dark slices', 'Intermediate Bright slices', 'Bright slices']
brightness_sem_entries = [(f'{xp} - {name}', *std_and_sem(df, f'%_agreement_{xp}')) for xp in ('XP1', 'XP2') for name, df in zip(brightness_names, brightness_dfs)]

print()
for (title, _, sem) in brightness_sem_entries:
    xp, name = title.split(' - ')
    print(f'SEM {xp} {name.lower()}:{sem}')

write_sem_report(os.path.join(plots_dir, plot_subdir, brightness_subdir, f'SEM_agreement_XP1_vs_XP2_dark_vs_bright_slices_{classif_method}_nucleus_level.txt'),
                 header="Comparing % agreement in annotations between XP1 and XP2\nNucleus level\n",
                 entries=brightness_sem_entries)

# %% [markdown]
# ##### Plot

# %%
means_xp1 = [df[['%_agreement_XP1']].mean().values[0] for df in brightness_dfs]
means_xp2 = [df[['%_agreement_XP2']].mean().values[0] for df in brightness_dfs]

fig = plot_agreement_bars(category_labels=['Dark slices', 'Intermediate slices', 'Bright slices'],
                          means_xp1=means_xp1,
                          means_xp2=means_xp2,
                          sems_xp1=[entry[2] for entry in brightness_sem_entries[:len(brightness_dfs)]],
                          sems_xp2=[entry[2] for entry in brightness_sem_entries[len(brightness_dfs):]],
                          stars=[pval_stars(test.kruskal_p) for test in brightness_tests],  # p-values: significance markers
                          title="% of agreement for slice brightness levels",
                          y_range=[20, 100],
                          display_SEM=display_SEM,
                          display_stars=display_stars)

fig.show()

# save png and html
save_figure(fig, os.path.join(plots_dir, plot_subdir, brightness_subdir, 'agreement_XP1_vs_XP2_dark_vs_bright_slices_nucleus_level'))

# %% [markdown]
# #### Nucleus-level - Assess variability between all 3 categories for each experiment

# %% [markdown]
# ##### Statistical tests

# %%
brightness_vs_tests = [run_group_tests([df['%_agreement_XP1'] for df in brightness_dfs], '(Expe 1) dark vs. intermediate vs. bright'),
                       run_group_tests([df['%_agreement_XP2'] for df in brightness_dfs], '(Expe 2) dark vs. intermediate vs. bright')]
for test in brightness_vs_tests:
    print(test.anova_text)
    print(test.kruskal_text)

# %% [markdown]
# ### Smoothed % agreement vs mean brightness

# %% [markdown]
# Smoothed Line Plot (Rolling Average or LOWESS)
# If there’s noise in the data, a smoothed line plot (e.g., with a rolling average) can help show overall trends.
#
# Smoothed lines: Shows the trend across brightness levels while reducing noise.
#
# Rolling Average: Helps reveal any underlying pattern without focusing on point-by-point variations.

# %%
fig = plot_smoothed_agreement_vs_brightness(df_global_agreement, window_size=30)

fig.show()

# save png and html
save_figure(fig, os.path.join(plots_dir, plot_subdir, brightness_subdir, 'agreement_smoothed_brightness'))
