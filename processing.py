
"""
Experts annotation experiment analysis

This notebook contains all data processing applied to the expert annotations.

Repository structure and files to upload before executing this notebook:

/data

---- /csv: images_metadata.csv

---- /experiment_1/labels: .csv files containing annotations for experiment 1 (columns: X, Y, Slice), 1 file per participant and per image, named: ParticipantName_ImageID (where ImageID is a number, here 1, ... 18)

---- /experiment_2/labels: same for experiment 2

Notebook outputs:

xxxx

"""
import os
import sys
import pandas as pd
import regex as re
import numpy as np
import math

from skimage.io import imread
import plotly.graph_objects as go
import plotly.colors as pc

from scipy.stats import f_oneway, kruskal
import statsmodels.formula.api as smf
import hdbscan

sys.path.append(os.path.dirname(os.getcwd()))
from utils import *

pd.options.mode.chained_assignment = None

color_XP1 = '#f35119'
color_XP2 = '#19bbf3'
name_XP1 = 'Expe 1: random slices, no scrolling'
name_XP2 = 'Expe 2: sequential slices, full scrolling'

def pval_stars(pvalue):
    if pvalue <= 0.001:
        return '***'
    elif pvalue <= 0.01:
        return '**'
    elif pvalue <= 0.05:
        return '*'
    else:
        return ''
    
def pval_stars_MEM(MEM_result):

    list_ = [f'{i}: {p}{pval_stars(p)}' for i, p in zip(MEM_result.pvalues.index, MEM_result.pvalues.values)]

    out_txt = ''

    for el in list_:
        out_txt += el + '\n'

    return out_txt

# %%
data_dir = 'data'
labels_dir = 'labels'
XP1_path = os.path.join(data_dir, labels_dir, 'experiment_1')
XP2_path = os.path.join(data_dir, labels_dir, 'experiment_2')
raw_labels_dir = 'raw_labels'
useable_labels_dir = 'useable_labels'
csv_dir = os.path.join(data_dir, 'csv')
plots_dir = os.path.join(data_dir, 'plots')
images_dir = os.path.join(data_dir, 'images')
form_fname = 'CLEAN_form.csv'

if not os.path.exists(os.path.join(XP1_path, useable_labels_dir)):
    os.makedirs(os.path.join(XP1_path, useable_labels_dir))

if not os.path.exists(os.path.join(XP2_path, useable_labels_dir)):
    os.makedirs(os.path.join(XP2_path, useable_labels_dir))

if not os.path.exists(csv_dir):
    os.makedirs(csv_dir)

if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)

# %% [markdown]
# # Data processing: get participants list for each experiment

# %%
def get_participants_images(XP_path, raw_labels_dir='raw_labels'):

    labels_dir_XP = os.path.join(XP_path, raw_labels_dir)
    participants_images_XP = [os.path.splitext(filename)[0] for filename in os.listdir(labels_dir_XP)]
    participants_images_XP = [x.split('_') for x in participants_images_XP]
    
    df_participants_images_XP = pd.DataFrame(participants_images_XP, columns=['participant', 'image'])
    df_participants_images_XP['image'] = df_participants_images_XP['image'].astype(int)
    df_participants_images_XP = df_participants_images_XP.sort_values(['participant', 'image'])
    df_participants_images_XP[f'XP{int(XP_path[-1])}'] = 1
    df_participants_images_XP = df_participants_images_XP.reset_index(drop=True)

    participants_names = list(df_participants_images_XP.participant.unique())
    print(f'{len(participants_names)} participants in XP{int(XP_path[-1])}: {participants_names}')
    
    return df_participants_images_XP

# %%
df_participants_images_XP1 = get_participants_images(XP1_path)
df_participants_images_XP2 = get_participants_images(XP2_path)

# merge and save
df_participants_images = pd.merge(df_participants_images_XP1, df_participants_images_XP2, on=['participant', 'image'], how='outer').fillna(0, inplace=True)
df_participants_images['XP1'] = df_participants_images['XP1'].astype(int)
df_participants_images['XP2'] = df_participants_images['XP2'].astype(int)
df_participants_images = df_participants_images.sort_values(['participant', 'image']).reset_index(drop=True)
df_participants_images.to_csv(os.path.join(csv_dir, 'participants.csv'), index=False, sep=';')

# %% [markdown]
# # Data processing: counting the number of nuclei

# %%
# images_metadata
imgs_meta = pd.read_csv(os.path.join(csv_dir, 'images_metadata.csv'), sep=';')
imgs_meta

# %%
def get_nucl_count(expe, imgs_meta, raw_labels_dir='raw_labels', useable_labels_dir = 'useable_labels', lag=5):

    XP_path = XP1_path if expe == 1 else XP2_path
    labels_dir_XP = os.path.join(XP_path, raw_labels_dir)
    fnames = os.listdir(labels_dir_XP)

    df_nucl_count = pd.DataFrame(columns=['participant', 'image', 'slice', 'nb_nuclei'])

    for id_, fname in enumerate(fnames):

        try:

            df = pd.read_csv(os.path.join(labels_dir_XP, fname))
            participant, img_nb = fname.split('_')
            img_nb = int(img_nb.replace('.csv', ''))

            tmp = imgs_meta[imgs_meta.image == img_nb].reset_index(drop=True)

            nb_slices = tmp.loc[0]['nb_slices']
            UL_corner_y = tmp.loc[0]['UL_corner_y']
            UL_corner_x = tmp.loc[0]['UL_corner_x']
            BR_corner_y = tmp.loc[0]['BR_corner_y']
            BR_corner_x = tmp.loc[0]['BR_corner_x']

            if 'Slice' in df.columns and 'Ch' in df.columns:
                df = df[df.Slice == 0]
                df = df.drop(columns='Slice')  # , inplace=True
                df = df.rename(columns={'Ch': 'Slice'})
            if 'Ch' in df.columns:
                df = df.rename(columns={'Ch': 'Slice'})
            if img_nb == 1:
                df['Slice'] = 1    

            # replace slices names
            default_slices_order = list(range(1, nb_slices + 1))
            if expe == 1:
                new_slices_order = [int(x) for x in tmp.slice_order_XP1.loc[0].replace('[', '').replace(']', '').split(', ')]
            else:
                new_slices_order = list(range(nb_slices))
            df['Slice'] = df['Slice'].replace(default_slices_order, new_slices_order)             

            # filter df to keep only nuclei within the image boundaries (with a defined lag)
            filtered_df = df[(df.X >= UL_corner_x - lag) & (df.X <= BR_corner_x + lag) & (df.Y >= UL_corner_y - lag) & (df.Y <= BR_corner_y + lag)]

            # process
            filtered_df = filtered_df.drop_duplicates(subset=['X', 'Y', 'Slice']).reset_index(drop=True)
            filtered_df = filtered_df[[' ', 'X', 'Y', 'Slice']]
            filtered_df = filtered_df.rename(columns={' ':'Nucleus', 'Ch': 'Slice'})
            filtered_df.Nucleus = list(range(1, len(filtered_df.Nucleus) + 1))

            # save filtered_df to useable_labels
            filtered_df.to_csv(os.path.join(XP_path, useable_labels_dir, f'{participant}_{img_nb}.csv'), index=False, sep=';')

            # nucl_count df
            df_nucl_count_tmp = pd.pivot_table(filtered_df, values='Nucleus', index=['Slice'], aggfunc='count')
            df_nucl_count_tmp['slice'] = df_nucl_count_tmp.index
            df_nucl_count_tmp.index.name = None
            df_nucl_count_tmp.columns = ['nb_nuclei', 'slice']
            df_nucl_count_tmp = df_nucl_count_tmp.reset_index(drop=True)
            df_nucl_count_tmp['participant'] = participant
            df_nucl_count_tmp['image'] = img_nb
            df_nucl_count_tmp = df_nucl_count_tmp[['participant', 'image', 'slice', 'nb_nuclei']]

            # add to df_nucl_count
            df_nucl_count = pd.concat([df_nucl_count, df_nucl_count_tmp], axis=0).reset_index(drop=True)

        except:
            print(f'WARNING with image {img_nb} --- annotated by: {participant} --- id {id_}')

    # sort df_nucl_count and save
    df_nucl_count['image'] = df_nucl_count['image'].astype(int)
    df_nucl_count['slice'] = df_nucl_count['slice'].astype(int)
    df_nucl_count = df_nucl_count.sort_values(by=['participant', 'image', 'slice']).reset_index(drop=True)

    df_nucl_count.to_csv(os.path.join(XP_path, f'nucl_count_experiment_{expe}.csv'), index=False, sep=';')

    return df_nucl_count

# %%
df_nucl_count_XP1 = get_nucl_count(expe=1, imgs_meta=imgs_meta, raw_labels_dir='raw_labels', useable_labels_dir = 'useable_labels', lag=5)
df_nucl_count_XP2 = get_nucl_count(expe=2, imgs_meta=imgs_meta, raw_labels_dir='raw_labels', useable_labels_dir = 'useable_labels', lag=5)

# %%
# merge 
df_nucl_count = pd.merge(df_nucl_count_XP1, df_nucl_count_XP2, on=['participant', 'image', 'slice'], how='outer', suffixes=('_XP1', '_XP2'))
df_nucl_count = df_nucl_count.sort_values(by=['participant', 'image', 'slice']).reset_index(drop=True)
df_nucl_count.to_csv(os.path.join(csv_dir, 'nucl_count_experiment_1_experiment_2.csv'), index=False, sep=';')

# %%
df_nucl_count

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
participants_both = np.unique(list(df_participants[(df_participants.XP1 == 1) & (df_participants.XP2 == 1)].participant))

# %%
# import matplotlib.pyplot as plt

# define a colour palette without hardcoding the colours: WITHOUT df_colors
# one colour per participant, and the same colour for the same participant across experiments
# colors in HEX
all_participants = np.unique(list(df_participants.participant))
participant_colors = {participant: color for participant, color in zip(all_participants, pc.qualitative.Plotly)}

# %%
df_nucl_count = pd.read_csv(os.path.join(csv_dir, 'nucl_count_experiment_1_experiment_2.csv'), sep=';')
imgs_meta = pd.read_csv(os.path.join(csv_dir, 'images_metadata.csv'), sep=';')
images_XP1 = list(imgs_meta[imgs_meta.keep_ind == 1].image)
images_XP2 = list(imgs_meta[imgs_meta.keep_vs == 1].image)
images_both = list(imgs_meta[(imgs_meta.keep_ind == 1) & (imgs_meta.keep_vs == 1)].image)

# %%
df_nucl_count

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

# %%
df_sum_nucl

# %% [markdown]
# ## Dot plot: nb annot / image / participants

# %%
plot_subdir = 'simple_nuclei_count'
if not os.path.exists(os.path.join(plots_dir, plot_subdir)):
    os.makedirs(os.path.join(plots_dir, plot_subdir))

# %%
def plot_nucl_count_per_image_per_participant(df_sum_nucl, expe, participants_XP, participant_colors, plots_dir, plot_subdir, yaxis_max_all, display=False):

  df_sum_nucl_XP = df_sum_nucl[df_sum_nucl['participant'].isin(participants_XP)]
  df_sum_nucl_XP = df_sum_nucl_XP.drop(columns='nb_nuclei_XP2') if expe == 1 else df_sum_nucl_XP.drop(columns='nb_nuclei_XP1')
  df_sum_nucl_XP.rename(columns={'nb_nuclei_XP1': 'nb_nuclei'}, inplace=True) if expe == 1 else df_sum_nucl_XP.rename(columns={'nb_nuclei_XP2': 'nb_nuclei'}, inplace=True)

  # Displays number of clicks (nuclei) by image by participant
  images = np.unique(df_sum_nucl['image'])

  nucl_count_pivot_XP = df_sum_nucl_XP.pivot(index='participant', columns='image', values='nb_nuclei')
  nucl_count_pivot_XP = nucl_count_pivot_XP.replace(0.0, np.nan)
  nucl_count_pivot_XP.columns = list(nucl_count_pivot_XP.columns)

  # Scatter plot
  df = nucl_count_pivot_XP.unstack().reset_index(name='Nombre de noyaux annotés')
  fig = px.scatter(df,
                  x='level_0',
                  y='Nombre de noyaux annotés',
                  color='participant',
                  color_discrete_map=participant_colors               
                  )
                  #  labels={"level_0": "Participants", "level_1": "Images", "Nombre de noyaux annotés": "Nombre de noyaux annotés"})
  fig.update_layout(title={'text': f'Number of annotated nuclei by image by participant - experiment {expe}', 'x': 0.5, 'xanchor': 'center', 'font': {'size': 24}},
                    xaxis_title="Participants",
                    yaxis_title="Number of annotated nuclei",
                    width=1800,
                    height=900,
                    xaxis=dict(
                        # title='Image',
                        title=dict(text= 'Image', font=dict(family='Arial', size=16)),
                        tickfont=dict(size=16),
                        # tickmode='linear',  # Set the tick mode to linear to display all integer ticks
                        tickvals=images,    # Use the 'images' array to explicitly set all tick values
                        ticktext=[f'image {str(image)}' for image in images],  # Convert them to strings if needed
                        type='category',
                        range=[-0.5, len(images)-0.5],
                    ),
                    yaxis=dict(
                        # title='Number of annotated nuclei',
                        title=dict(text= 'Number of annotated nuclei', font=dict(family='Arial', size=16)),
                        tickfont=dict(size=16),
                        range=[0, yaxis_max_all]
                    ),
                    legend=dict(
                        title='Participants',
                        title_font_size=16,
                        font=dict(size=14)
                    ),       
                  )
  fig.update_traces(marker=dict(size=10))
  if display:
    fig.show()

  # save
  fig.write_image(os.path.join(plots_dir, plot_subdir, f'nb_nuclei_per_image_per_participant_dot_experiment_{expe}.png'))
  fig.write_html(os.path.join(plots_dir, plot_subdir, f'nb_nuclei_per_image_per_participant_dot_experiment_{expe}.html'))
  fig.write_image(os.path.join(plots_dir, plot_subdir, f'nb_nuclei_per_image_per_participant_dot_experiment_{expe}.svg'))

# %%
# define a function that executes the plotting function for both experiments
def plot_nucl_count_per_image_per_participant_both_experiments(df_sum_nucl, participants_XP1, participants_XP2, participant_colors, plots_dir, plot_subdir, display=False):
    yaxis_max_all = df_sum_nucl[['nb_nuclei_XP1', 'nb_nuclei_XP2']].max().max()
    yaxis_max_all = math.ceil(yaxis_max_all / 10) * 10
    for expe in [1, 2]:
        participants_XP = participants_XP1 if expe == 1 else participants_XP2
        plot_nucl_count_per_image_per_participant(df_sum_nucl, expe, participants_XP, participant_colors, plots_dir, plot_subdir, yaxis_max_all, display=display)

# %%
plot_nucl_count_per_image_per_participant_both_experiments(df_sum_nucl, participants_XP1, participants_XP2, participant_colors, plots_dir, plot_subdir)

# %% [markdown]
# ## Expe 1 vs. Expe 2 - Mean and CV across participants

# %%
# # remove images 1 and 4 (not useable)
df_sum_nucl_vs = df_sum_nucl.copy()
df_sum_nucl_vs = df_sum_nucl_vs[~df_sum_nucl_vs.image.isin([1, 4])]

plot_subdir = 'simple_nuclei_count'
if not os.path.exists(os.path.join(plots_dir, plot_subdir)):
    os.makedirs(os.path.join(plots_dir, plot_subdir))

# %%
def get_agg_plot_values(df_sum_nucl_vs, metric='cv'):

    images = df_sum_nucl_vs.image.unique()
    
    mean_xp1_per_image, std_xp1_per_image = df_sum_nucl_vs[df_sum_nucl_vs['nb_nuclei_XP1'] != 0].groupby('image')['nb_nuclei_XP1'].agg(['mean', 'std']).values.T
    mean_xp2_per_image, std_xp2_per_image = df_sum_nucl_vs[df_sum_nucl_vs['nb_nuclei_XP2'] != 0].groupby('image')['nb_nuclei_XP2'].agg(['mean', 'std']).values.T

    if metric == 'mean':
        print(f'Global {metric} (mean of images) - experiment 1: {mean_xp1_per_image.mean()}')
        print(f'Global {metric} (mean of images) - experiment 2: {mean_xp2_per_image.mean()}')
        return images, mean_xp1_per_image, mean_xp2_per_image
    
    elif metric == 'cv':
        cv_percent_xp1_per_image = (std_xp1_per_image / mean_xp1_per_image) * 100
        cv_percent_xp2_per_image = (std_xp2_per_image / mean_xp2_per_image) * 100
        print(f'Global {metric} (mean of images) - experiment 1: {cv_percent_xp1_per_image.mean()}')
        print(f'Global {metric} (mean of images) - experiment 2: {cv_percent_xp2_per_image.mean()}')
        return images, cv_percent_xp1_per_image, cv_percent_xp2_per_image

def plot_agg_nucl_count_per_image(df_sum_nucl_vs, metric='cv', plots_dir=plots_dir, plot_subdir=plot_subdir, display=True):

    # Create the bar chart with two bars per image, one for experiment 1 and one for experiment 2
    data = [
        go.Bar(name=name_XP1,
            x=x_values,
            y=y1_values, 
            marker_color=color_XP1,
            text=[f"{str(int(np.round(x, 0)))}%" if metric == 'cv' else int(x)for x in y1_values],
            textposition='inside',
            textfont=dict(size=32, color='white'),
            textangle=270           
            ),
        go.Bar(name=name_XP2,
            x=x_values,
            y=y2_values,
            marker_color=color_XP2,
            text=[f"{str(int(np.round(x, 0)))}%" if metric == 'cv' else int(x)for x in y2_values],
            textposition='inside',
            textfont=dict(size=32, color='white'),
            textangle=270                                  
            )
    ]

    fig = go.Figure(data=data)

    # Change the bar mode to 'group' to place bars side by side for each image
    fig.update_layout(
        barmode='group', 
        title={'text': plot_title,
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 40}},
        width=1900,
        height=900,
        plot_bgcolor='#fafafa',
        yaxis=dict(
            title=dict(text=plot_title, font=dict(family='Arial', size=22)),
            tickfont=dict(size=32),
            range=[0, int(max(y1_values.max(), y2_values.max()) + 3)]
        ),
        xaxis=dict(title=dict(text='Image id', font=dict(family='Arial', size=22)),
                tickfont=dict(size=32),
                tickvals=x_values,
                ticktext=[f'{image}' for image in x_values],
                type='category'         
                ),
        legend=dict(
            title_font_size=32,
            font=dict(size=32),
            y=-0.15,
            x=0.15,
            orientation='h'
            )            
    )

    if display:
        fig.show()

    # Save the figure as image and HTML
    fig.write_image(os.path.join(plots_dir, plot_subdir, f'{metric}_nb_nuclei_per_image_experiment_1_experiment_2_all_participants.png'))
    fig.write_html(os.path.join(plots_dir, plot_subdir, f'{metric}_nb_nuclei_per_image_experiment_1_experiment_2_all_participants.html'))
    fig.write_image(os.path.join(plots_dir, plot_subdir, f'{metric}_nb_nuclei_per_image_experiment_1_experiment_2_all_participants.svg'))

# %%
metric = 'mean'
x_values, y1_values, y2_values = get_agg_plot_values(df_sum_nucl_vs, metric=metric)
plot_title = f'Mean number of annotated nuclei by image' if metric == 'mean' else f'Coefficient of variation (%) of number of annotated nuclei by image'

plot_agg_nucl_count_per_image(df_sum_nucl_vs, metric=metric, plots_dir=plots_dir, plot_subdir=plot_subdir, display=False)

metric = 'cv'
x_values, y1_values, y2_values = get_agg_plot_values(df_sum_nucl_vs, metric=metric)
plot_title = f'Mean number of annotated nuclei by image' if metric == 'mean' else f'Coefficient of variation (%) of number of annotated nuclei by image'

plot_agg_nucl_count_per_image(df_sum_nucl_vs, metric=metric, plots_dir=plots_dir, plot_subdir=plot_subdir, display=True)

# %% [markdown]
# # By nucleus: clustering + for each nucleus, identify border and central slices 

# %%
def get_useable_labels_df(expe_path, useable_labels_dir='useable_labels'):

    useable_labels_fnames = os.listdir(os.path.join(expe_path, useable_labels_dir))

    # init df
    df_annot_all = pd.DataFrame(columns=['participant', 'image', 'Slice', 'X', 'Y'])

    for fname in useable_labels_fnames:
        participant, img_nb = fname.split('_')
        img_nb = int(img_nb.replace('.csv', ''))
        df = pd.read_csv(os.path.join(expe_path, useable_labels_dir, fname), sep=';')
        df['participant'] = participant
        df['image'] = img_nb
        df = df[['participant', 'image', 'Slice', 'X', 'Y']]
        df_annot_all = pd.concat([df_annot_all, df], axis=0).reset_index(drop=True)

    # save to  expe_path
    df_annot_all = df_annot_all.sort_values(by=['participant', 'image', 'Slice']).reset_index(drop=True)
    df_annot_all.to_csv(os.path.join(expe_path, 'useable_labels_all.csv'), index=False, sep=';')

    return df_annot_all

# %%
df_annot_all_XP1 = get_useable_labels_df(XP1_path)
df_annot_all_XP2 = get_useable_labels_df(XP2_path)

# %% [markdown]
# ## HDBSCAN Clustering - participants & slices

# %% [markdown]
# ## Compute clusters for each experiment 

# %%
def compute_clusters(expe, expe_path, XP1_path, XP2_path, images_to_keep, df_points, df_participants, clustering_method='HDBSCAN', min_cluster_size=4, min_samples=None, outliers_min_dist=8):

    clustered_labels_dir = 'clustered_labels'
    if not os.path.exists(os.path.join(expe_path, clustered_labels_dir)):
        os.makedirs(os.path.join(expe_path, clustered_labels_dir))

    for img_nb in images_to_keep:

        if expe not in [1, 2]:

            clusters_df_XP1 = pd.read_csv(os.path.join(XP1_path, clustered_labels_dir, f'{img_nb}_Clusters_{clustering_method}.csv'), sep=';')
            clusters_df_XP2 = pd.read_csv(os.path.join(XP2_path, clustered_labels_dir, f'{img_nb}_Clusters_{clustering_method}.csv'), sep=';')
            clusters_df_XP1['experiment'] = 'XP1'
            clusters_df_XP2['experiment'] = 'XP2'
            df_image = pd.concat([clusters_df_XP1, clusters_df_XP2], axis=0)

        else:
            df_image = df_points[df_points['image'] == img_nb]    

        XY = df_image[['X', 'Y']].values
        Z = df_image['Slice'].values.reshape(-1, 1)
        data_for_clustering = np.hstack([XY, Z])
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric='euclidean')
        df_image['cluster'] = clusterer.fit_predict(data_for_clustering)

        # fix potential clustering issues
        df_image['cluster'] = df_image['cluster'].astype(str)

        if expe in [1, 2]:
            nb_participants = len(df_participants[(df_participants.image == img_nb) & (df_participants.XP2 == 1)]) if expe == 2 else len(df_participants[(df_participants.image == img_nb) & (df_participants.XP1 == 1)])

        else:
            nb_participants_XP1 = len(df_participants[(df_participants.image == img_nb) & (df_participants.XP1 == 1)])
            nb_participants_XP2 = len(df_participants[(df_participants.image == img_nb) & (df_participants.XP2 == 1)])
            nb_participants = nb_participants_XP1 + nb_participants_XP2
        
        df_image = enforce_slice_constraints(df_image,
                                            max_annotations_per_slice=nb_participants,
                                            min_cluster_size=min_cluster_size,
                                            min_samples=min_samples)
        
        df_image['cluster_init'] = df_image['cluster'].astype(int)
        df_image = df_image.sort_values(by='cluster').reset_index(drop=True)

        # OUTLIERS classés -1
        outliers_ixs = list(df_image[(df_image.cluster_init == -1) | (df_image.subcluster == -1)].index)  ####
        if len(outliers_ixs) > 0:
            df_image = check_outliers(df_image=df_image, outliers_ixs=outliers_ixs, outliers_min_dist=outliers_min_dist)

        # OUTLIERS - trop peu de points
        df_image_pivot = df_image.pivot_table(index='cluster', values='Slice', aggfunc=['count', 'min', 'max'], fill_value=0)
        df_image_pivot['cluster'] = df_image_pivot.index
        df_image_pivot.columns = ['count', 'min', 'max', 'cluster']
        df_image_pivot = df_image_pivot.sort_values(by='count').reset_index(drop=True)
        df_image_pivot['nb_slices'] = [max_ - min_ + 1 for min_, max_ in zip(df_image_pivot['min'], df_image_pivot['max'])]
        df_image_pivot['to_check'] = [True if count == 1 else True if count/nb_slices < 4 else False for nb_slices, count in zip(df_image_pivot['nb_slices'], df_image_pivot['count'])]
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

        # final processing + save
        df_image['cluster'] = df_image['cluster'].astype(int)
        df_image = df_image.sort_values(by='cluster').reset_index(drop=True)
        df_image.to_csv(os.path.join(expe_path, clustered_labels_dir, f'{img_nb}_Clusters_HDBSCAN.csv'), index=False, sep=';')




# %%
order = ['Participant-I', 'Participant-J', 'Participant-B', 'Participant-C', 'Participant-E', 'Participant-K', 'Participant-G', 'Participant-D', 'Participant-F', 'Participant-A', 'Participant-H']    

clustering_method = 'HDBSCAN'

expe = 1
expe_path = XP1_path if expe == 1 else XP2_path
images_to_keep = [x for x in images_XP1 if x != 1] if expe == 1 else images_XP2
# images_to_keep = [11]

df_annot_all = pd.read_csv(os.path.join(expe_path, 'useable_labels_all.csv'), sep=';')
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
# images_to_keep = [11]

df_annot_all = pd.read_csv(os.path.join(expe_path, 'useable_labels_all.csv'), sep=';')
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
def plot_clusters(expe, expe_path, expe_name, plots_dir, images_dir, images_to_keep, imgs_meta, clustering_method, heatmap=False):

    # heatmap legend (True), or legend with discrete cluster numbers and distinct colours (False)

    clustered_labels_dir = 'clustered_labels'
    if not os.path.exists(os.path.join(expe_path, clustered_labels_dir)):
        os.makedirs(os.path.join(expe_path, clustered_labels_dir))

    expe_dirname = f'experiment_{expe}' if expe in [1, 2] else 'both_experiments'

    plots_dir_3D = os.path.join(plots_dir, '3D_representation_clusters', expe_dirname, 'HDBSCAN')
    if not os.path.exists(plots_dir_3D):
        os.makedirs(plots_dir_3D)    

    plots_dir_2D = os.path.join(plots_dir, '2D_representation_clusters', expe_dirname, 'HDBSCAN')
    if not os.path.exists(plots_dir_2D):
        os.makedirs(plots_dir_2D)      

    for img_nb in images_to_keep:

        df_image = pd.read_csv(os.path.join(expe_path, clustered_labels_dir, f'{img_nb}_Clusters_HDBSCAN.csv'), sep=';')

        if not heatmap:
            df_image['cluster'] = df_image['cluster'].astype(str)

        ### ------------------- PLOTS
        origin_size = int(imgs_meta[imgs_meta.image == img_nb].original_size.values[0])
        color_palette = pc.qualitative.Plotly + pc.qualitative.Vivid + pc.qualitative.Alphabet_r + pc.qualitative.Set1 + pc.qualitative.T10 + pc.qualitative.G10
        color_map = {str(cluster): color_palette[i % len(color_palette)] for i, cluster in enumerate(np.unique(df_image['cluster']))}
        df_image_no_outliers = df_image[df_image.cluster != '-1']

        # 3D plot
        clusters_3D_plot(expe_name=expe_name,
                            img_nb=img_nb,
                            df_image=df_image,
                            height=900,
                            width=900,
                            origin_size=origin_size,
                            color_map=color_map,
                            display=False,
                            clustering_method=clustering_method,
                            output_dir=plots_dir_3D,
                            outliers=True)

        # 3D plot
        clusters_3D_plot(expe_name=expe_name,
                            img_nb=img_nb,
                            df_image=df_image_no_outliers,
                            height=900,
                            width=900,
                            origin_size=origin_size,
                            color_map=color_map,
                            display=False,
                            clustering_method=clustering_method,
                            output_dir=plots_dir_3D,
                            outliers=False)

        # get original image for 2D plots 
        img = imread(os.path.join(images_dir, f'{img_nb}.tif'))
        first_slice = imgs_meta[imgs_meta.image == img_nb][['first_slice']].values[0][0]
        last_slice = imgs_meta[imgs_meta.image == img_nb][['last_slice']].values[0][0]
        original_size = imgs_meta[imgs_meta.image == img_nb][['original_size']].values[0][0]
        img = img[first_slice:last_slice+1]    

        # 2D plot
        clusters_2D_plot(expe_name=expe_name, 
                            img_nb=img_nb,
                            img=img,
                            df_image=df_image,
                            height=900,
                            width=900,
                            origin_size=original_size,
                            color_map=color_map,
                            display=False,
                            clustering_method=clustering_method,
                            output_dir=plots_dir_2D,
                            outliers=True)

        # 2D plot
        clusters_2D_plot(expe_name=expe_name, 
                            img_nb=img_nb,
                            img=img,
                            df_image=df_image_no_outliers,
                            height=900,
                            width=900,
                            origin_size=original_size,
                            color_map=color_map,
                            display=False,
                            clustering_method=clustering_method,
                            output_dir=plots_dir_2D,
                            outliers=False)


# %%
min_cluster_size = 4
min_samples = None
outliers_min_dist = 8

clustering_method = 'HDBSCAN'

heatmap = False
expe = 2
expe_path = XP1_path if expe == 1 else XP2_path
expe_name = name_XP1 if expe == 1 else name_XP2
images_to_keep = [x for x in images_XP1 if x != 1] if expe == 1 else images_XP2
images_to_keep = [18]

plot_clusters(expe=expe,
              expe_path=expe_path,
              expe_name=expe_name,
              plots_dir=plots_dir,
              images_dir=images_dir,
              images_to_keep=images_to_keep,
              imgs_meta=imgs_meta,
              clustering_method=clustering_method,
              heatmap=False)

# %% [markdown]
# ## Merge annotations for XP1 and XP2 - HDBSCAN

# %%
clustering_method = 'HDBSCAN'

clustered_labels_dir_all = os.path.join(data_dir, labels_dir, 'both_experiments')
if not os.path.exists(clustered_labels_dir_all):
    os.makedirs(clustered_labels_dir_all)

clustered_labels_dir = 'clustered_labels'

plots_dir_3D = os.path.join(plots_dir, '3D_representation_clusters', f'both_experiments', clustering_method)
if not os.path.exists(plots_dir_3D):
    os.makedirs(plots_dir_3D)

plots_dir_2D = os.path.join(plots_dir, '2D_representation_clusters', f'both_experiments', clustering_method)
if not os.path.exists(plots_dir_2D):
    os.makedirs(plots_dir_2D)

images_dir = os.path.join(data_dir, 'images')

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
images_to_keep = [x for x in images_XP1 if x != 1] if expe == 1 else images_XP2
images_to_keep = [18]

plot_clusters(expe=expe,
              expe_path=expe_path,
              expe_name=expe_name,
              plots_dir=plots_dir,
              images_dir=images_dir,
              images_to_keep=images_to_keep,
              imgs_meta=imgs_meta,
              clustering_method=clustering_method,
              heatmap=False)

# %% [markdown]
# ## Label nuclei slices

# %% [markdown]
# ### Classification: position, brightness, weighted

# %%
# from skimage.io import imread

imgs_meta = pd.read_csv(os.path.join(csv_dir, 'images_metadata.csv'), sep=';')
images_XP1 = list(imgs_meta[imgs_meta.keep_ind == 1].image)
images_XP2 = list(imgs_meta[imgs_meta.keep_vs == 1].image)
images_both = list(imgs_meta[(imgs_meta.keep_ind == 1) & (imgs_meta.keep_vs == 1)].image)

clustered_labels_dir_all = os.path.join(data_dir, labels_dir, 'both_experiments', 'clustered_labels')
clustering_method = 'HDBSCAN'
images_dir = os.path.join(data_dir, 'images')

# init clusters_df_all_images
clusters_df_all_images = pd.DataFrame(columns=['participant', 'image', 'Slice', 'X', 'Y', 'cluster', 'subcluster', 'cluster_init', 'experiment',
                                               'Y_min', 'Y_max', 'X_min', 'X_max', 'mean_brightness',
                                               'Slice_min', 'Slice_max', 'nb_slices',
                                               'position_category', 'brightness_category', 'weighted_category', 'adjusted_category'])

for img_nb in images_XP2:
    
    clusters_df = pd.read_csv(os.path.join(clustered_labels_dir_all, f'{img_nb}_Clusters_{clustering_method}.csv'), sep=';')
    # clusters_df = clusters_df[clusters_df.cluster != -1].reset_index(drop=True)  # A REGLER PLUS TYARD

    # ---------------------------- BRIGHTNESS

    # read and process image
    img = imread(os.path.join(images_dir, f'{img_nb}.tif'))
    first_slice = imgs_meta[imgs_meta.image == img_nb][['first_slice']].values[0][0]
    last_slice = imgs_meta[imgs_meta.image == img_nb][['last_slice']].values[0][0]
    original_size = imgs_meta[imgs_meta.image == img_nb][['original_size']].values[0][0]
    img = img[first_slice:last_slice+1]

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
    df_ranges['mean_brightness'] = [img[slice, y_min:y_max, x_min:x_max].mean() for cluster, slice, y_min, y_max, x_min, x_max in zip(df_ranges['cluster'], df_ranges['Slice'], df_ranges['Y_min'], df_ranges['Y_max'], df_ranges['X_min'], df_ranges['X_max'])]
    clusters_df = pd.merge(clusters_df, df_ranges, on=['cluster', 'Slice'], how='outer').reset_index(drop=True)

    # ---------------------------- CATEGORIES
    clusters_df['Slice_min'] = clusters_df.groupby('cluster')['Slice'].transform('min')
    clusters_df['Slice_max'] = clusters_df.groupby('cluster')['Slice'].transform('max')
    clusters_df['nb_slices'] = clusters_df['Slice_max'] - clusters_df['Slice_min'] + 1
    categories_list_all_rows = [compute_slice_category(clusters_df.loc[ind],
                                                    brightness_bright_threshold=50,
                                                    brightness_dark_threshold=15,
                                                    position_weight=0.5,
                                                    brightness_weight=0.5,
                                                    threshold_weight=0.5) for ind in list(clusters_df.index)]

    clusters_df['position_category'] = [x[0] for x in categories_list_all_rows]
    clusters_df['brightness_category'] = [x[1] for x in categories_list_all_rows]
    clusters_df['weighted_category'] = [x[2] for x in categories_list_all_rows]
    clusters_df['adjusted_category'] = [x[3] for x in categories_list_all_rows]

    # save
    clusters_df.to_csv(os.path.join(clustered_labels_dir_all, f'{img_nb}_Clusters_{clustering_method}.csv'), index=False, sep=';')
    clusters_df_all_images = pd.concat([clusters_df_all_images, clusters_df], axis=0).reset_index(drop=True)

# save
clusters_df_all_images.to_csv(os.path.join(clustered_labels_dir_all, f'all_images_Clusters_{clustering_method}.csv'), index=False, sep=';')

# %%
pd.pivot_table(clusters_df_all_images,
               values='Slice',
               index=['position_category', 'brightness_category', 'weighted_category', 'adjusted_category'],
               aggfunc='count')

# %%
pd.pivot_table(clusters_df_all_images,
               values='Slice',
               index=['position_category', 'brightness_category', 'weighted_category', 'adjusted_category'],
               aggfunc='count')

# %% [markdown]
# ### Data processing

# %%
imgs_meta = pd.read_csv(os.path.join(csv_dir, 'images_metadata.csv'), sep=';')
images_XP1 = list(imgs_meta[imgs_meta.keep_ind == 1].image)
images_XP2 = list(imgs_meta[imgs_meta.keep_vs == 1].image)
images_both = list(imgs_meta[(imgs_meta.keep_ind == 1) & (imgs_meta.keep_vs == 1)].image)

# %%
clusters_df_all_images = pd.read_csv(os.path.join(clustered_labels_dir_all, f'all_images_Clusters_{clustering_method}.csv'), sep=';').drop_duplicates().reset_index(drop=True)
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
df_nucl_analysis.to_csv(os.path.join(clustered_labels_dir_all, f'all_images_Nuclei_count_{clustering_method}.csv'), index=False, sep=';')

df_nucl_analysis.tail()

# %% [markdown]
# ## Calculate indicators for nuclei of border and central slices (indiv nucl & global)

# %%
display_SEM = True
display_stars = True

# %% [markdown]
# ### Data processing

# %%
clustered_labels_dir_all = os.path.join(data_dir, labels_dir, 'both_experiments', 'clustered_labels')
if not os.path.exists(clustered_labels_dir_all):
    os.makedirs(clustered_labels_dir_all)

clustered_labels_dir = 'clustered_labels'
clustering_method = 'HDBSCAN'

images_dir = os.path.join(data_dir, 'images')

# %%
plot_subdir = os.path.join('agreement_by_category')
if not os.path.exists(os.path.join(plots_dir, plot_subdir)):
    os.makedirs(os.path.join(plots_dir, plot_subdir))

brightness_subdir = os.path.join('by_brightness')
if not os.path.exists(os.path.join(plots_dir, plot_subdir, brightness_subdir)):
    os.makedirs(os.path.join(plots_dir, plot_subdir, brightness_subdir))

position_subdir = os.path.join('by_position')
if not os.path.exists(os.path.join(plots_dir, plot_subdir, position_subdir)):
    os.makedirs(os.path.join(plots_dir, plot_subdir, position_subdir))

imgs_meta = pd.read_csv(os.path.join(csv_dir, 'images_metadata.csv'), sep=';')
images_XP1 = list(imgs_meta[imgs_meta.keep_ind == 1].image)
images_XP2 = list(imgs_meta[imgs_meta.keep_vs == 1].image)
images_both = list(imgs_meta[(imgs_meta.keep_ind == 1) & (imgs_meta.keep_vs == 1)].image)

# %%
df_global_agreement = pd.read_csv(os.path.join(clustered_labels_dir_all, f'all_images_Nuclei_count_{clustering_method}.csv'), sep=';')
df_participants = pd.read_csv(os.path.join(csv_dir, 'participants.csv'), sep=';')
df_participants_count_by_img = pd.pivot_table(df_participants, values=['XP1', 'XP2'], index='image', aggfunc='sum')
df_participants_count_by_img.columns = [f'{x}_participants' for x in df_participants_count_by_img.columns]
df_global_agreement = pd.merge(df_global_agreement, df_participants_count_by_img, on='image', how='inner')
df_global_agreement = df_global_agreement[df_global_agreement.cluster != -1]
nb_participants_XP1 = len(df_participants[(df_participants.image == img_nb) & (df_participants.XP1 == 1)])
nb_participants_XP2 = len(df_participants[(df_participants.image == img_nb) & (df_participants.XP2 == 1)])
df_global_agreement = df_global_agreement[(df_global_agreement.XP1 <= nb_participants_XP1) & (df_global_agreement.XP2 <= nb_participants_XP2)].reset_index(drop=True)
df_global_agreement['%_agreement_XP1'] = [vote / total for vote, total in zip(df_global_agreement.XP1, df_global_agreement.XP1_participants)]
df_global_agreement['%_agreement_XP2'] = [vote / total for vote, total in zip(df_global_agreement.XP2, df_global_agreement.XP2_participants)]
df_global_agreement.to_csv(os.path.join(csv_dir, f'agreement_by_nucleus_{clustering_method}.csv'), index=False, sep=';')
df_global_agreement.head()

# %%
classif_method = 'adjusted_category'  # position_category, weighted_category, adjusted_category

df_middle_slices_agreement = df_global_agreement[df_global_agreement[classif_method]=='middle']
df_border_slices_agreement = df_global_agreement[df_global_agreement[classif_method]=='border']

print(f'----------- using {classif_method} -----------')
print(f'{len(df_middle_slices_agreement)} middle slices')
print(f'{len(df_border_slices_agreement)} border slices')

pd.pivot_table(df_global_agreement, values=['mean_brightness'], index=classif_method, aggfunc='mean')

# %%
100*df_global_agreement['%_agreement_XP1'].mean()

# %%
100*df_global_agreement['%_agreement_XP2'].mean()

# %% [markdown]
# ### Global

# %%
# mean by image
pd.pivot_table(df_global_agreement, values=['%_agreement_XP1', '%_agreement_XP2'], index=['image'], aggfunc='mean')

# %%
# mean - same weight for each image
pd.pivot_table(df_global_agreement, values=['%_agreement_XP1', '%_agreement_XP2'], index=['image'], aggfunc='mean').mean()

# %%
# mean across all nuclei, each nucleus has the same weight
df_global_agreement[['%_agreement_XP1', '%_agreement_XP2']].mean()

# %% [markdown]
# ### Border vs. middle slices

# %%
classif_method = 'adjusted_category'  # position_category, weighted_category, adjusted_category

df_middle_slices_agreement = df_global_agreement[df_global_agreement[classif_method]=='middle']
df_border_slices_agreement = df_global_agreement[df_global_agreement[classif_method]=='border']

print(f'----------- using {classif_method} -----------')
print(f'{len(df_middle_slices_agreement)} middle slices')
print(f'{len(df_border_slices_agreement)} border slices')

pd.pivot_table(df_global_agreement, values=['mean_brightness'], index=classif_method, aggfunc='mean')

# %%
pd.pivot_table(df_global_agreement, values=['%_agreement_XP1', '%_agreement_XP2'], index=['image', classif_method], aggfunc='mean')

# %% [markdown]
# #### Nucleus-level - Assess variability between XP1 and XP2 for each category: middle, border

# %%
# mean across all nuclei, each nucleus has the same weight
print('middle')
df_middle_slices_agreement[['%_agreement_XP1', '%_agreement_XP2']].mean()

# %%
# mean across all nuclei, each nucleus has the same weight
print('border')
df_border_slices_agreement[['%_agreement_XP1', '%_agreement_XP2']].mean()

# %% [markdown]
# ##### Statistical tests

# %%
df_global_agreement[classif_method] = df_global_agreement[classif_method].astype('category')

agreement_by_expe_middle_slices = [df_middle_slices_agreement['%_agreement_XP1'], df_middle_slices_agreement['%_agreement_XP2']]
agreement_by_expe_border_slices = [df_border_slices_agreement['%_agreement_XP1'], df_border_slices_agreement['%_agreement_XP2']]

stat_anova_middle, pval_anova_middle = f_oneway(*agreement_by_expe_middle_slices)
stat_kruskal_middle, pval_kruskal_middle = kruskal(*agreement_by_expe_middle_slices)
stat_anova_border, pval_anova_border = f_oneway(*agreement_by_expe_border_slices)
stat_kruskal_border, pval_kruskal_border = kruskal(*agreement_by_expe_border_slices)

# Prepare concise and informative annotation text
ANOVA_text_middle = f'ANOVA (middle slices) Expe 1 vs. Expe 2 - F: {stat_anova_middle:.2f}, p: {pval_anova_middle:.2e}{pval_stars(pval_anova_middle)}'
Kruskal_text_middle = f'Kruskal (middle slices) Expe 1 vs. Expe 2 - H: {stat_kruskal_middle:.2f}, p: {pval_kruskal_middle:.2e}{pval_stars(pval_kruskal_middle)}'
ANOVA_text_border = f'ANOVA (border slices) Expe 1 vs. Expe 2 - F: {stat_anova_border:.2f}, p: {pval_anova_border:.2e}{pval_stars(pval_anova_border)}'
Kruskal_text_border = f'Kruskal (border slices) Expe 1 vs. Expe 2 - H: {stat_kruskal_border:.2f}, p: {pval_kruskal_border:.2e}{pval_stars(pval_kruskal_border)}'
print(ANOVA_text_middle)
print(Kruskal_text_middle)
print(ANOVA_text_border)
print(Kruskal_text_border)

# Save ANOVA_text_border and Kruskal_text_border to a text file
with open(os.path.join(plots_dir, plot_subdir, position_subdir, f'tests_agreement_XP1_vs_XP2_middle_vs_border_slices_{classif_method}_test_stats_nucleus_level.txt'), 'w') as f:

    f.write(f"Comparing % agreement in annotations between XP1 and XP2 \nCategorization method: {classif_method}\n")
    f.write("Is not the most relevant to check if the bar plots differences in agreement_XP1_vs_XP2_middle_vs_border_slices plots are significant, because these tests are performed on the whole nuclei dataset, whereas the means calculated for the plots are aggregated scores giving each image the same weight\n\n")

    f.write(f'{ANOVA_text_middle}\n')
    f.write(f'{Kruskal_text_middle}\n')
    f.write(f'{ANOVA_text_border}\n')
    f.write(f'{Kruskal_text_border}\n')

# %% [markdown]
# ##### SEM

# %%
std_middle_slices_agreement_XP1 = df_middle_slices_agreement[['%_agreement_XP1']].std().values[0]
SEM_middle_slices_agreement_XP1 = (std_middle_slices_agreement_XP1 / np.sqrt(len(df_middle_slices_agreement)))

std_border_slices_agreement_XP1 = df_border_slices_agreement[['%_agreement_XP1']].std().values[0]
SEM_border_slices_agreement_XP1 = (std_border_slices_agreement_XP1 / np.sqrt(len(df_border_slices_agreement)))

std_middle_slices_agreement_XP2 = df_middle_slices_agreement[['%_agreement_XP2']].std().values[0]
SEM_middle_slices_agreement_XP2 = (std_middle_slices_agreement_XP2 / np.sqrt(len(df_middle_slices_agreement)))

std_border_slices_agreement_XP2 = df_border_slices_agreement[['%_agreement_XP2']].std().values[0]
SEM_border_slices_agreement_XP2 = (std_border_slices_agreement_XP2 / np.sqrt(len(df_border_slices_agreement)))

with open(os.path.join(plots_dir, plot_subdir, position_subdir, f'SEM_agreement_XP1_vs_XP2_middle_vs_border_slices_{classif_method}_nucleus_level.txt'), 'w') as f:

    f.write(f"Comparing % agreement in annotations between XP1 and XP2 \nCategorization method: {classif_method}\n")
    f.write(f"Nucleus level\n")
    f.write(f'\n')
    f.write(f"XP1 - Middle slices:\n")
    f.write(f"std: {std_middle_slices_agreement_XP1:.2e}\n")
    f.write(f"SEM: {SEM_middle_slices_agreement_XP1:.2e}\n")
    f.write(f'\n')
    f.write(f"XP1 - Border slices:\n")
    f.write(f"std: {std_border_slices_agreement_XP1:.2e}\n")
    f.write(f"SEM: {SEM_border_slices_agreement_XP1:.2e}\n")
    f.write(f'\n')
    f.write(f"XP2 - Middle slices:\n")
    f.write(f"std: {std_middle_slices_agreement_XP2:.2e}\n")
    f.write(f"SEM: {SEM_middle_slices_agreement_XP2:.2e}\n")
    f.write(f'\n')
    f.write(f"XP2 - Border slices:\n")
    f.write(f"std: {std_border_slices_agreement_XP2:.2e}\n")
    f.write(f"SEM: {SEM_border_slices_agreement_XP2:.2e}\n")

# %% [markdown]
# ##### Plot

# %%
middle_xp1, middle_xp2 = df_middle_slices_agreement[['%_agreement_XP1']].mean().values[0], df_middle_slices_agreement[['%_agreement_XP2']].mean().values[0]
border_xp1, border_xp2 = df_border_slices_agreement[['%_agreement_XP1']].mean().values[0], df_border_slices_agreement[['%_agreement_XP2']].mean().values[0]

# p-values: significance markers
sig_middle = pval_stars(pval_kruskal_middle)
sig_border = pval_stars(pval_kruskal_border)

def compute_inside_text(val):
    return f"{str(np.round(100 * val, 1))}%"

data = [
    go.Bar(name=name_XP1,
           x=['Middle slices', 'Border slices'],
           y=[middle_xp1 * 100, border_xp1 * 100],
           marker_color=color_XP1,
           text=[compute_inside_text(middle_xp1), compute_inside_text(border_xp1)],
           textposition='inside',
           textfont=dict(size=32, color='white'),
        error_y=dict(
            type='data',
            array=[SEM_middle_slices_agreement_XP1 * 100, SEM_border_slices_agreement_XP1 * 100],
            visible=True,
            color='black',
            thickness=2,
            width=5
        ) if display_SEM else None              
),
    go.Bar(name=name_XP2,
           x=['Middle slices', 'Border slices'],
           y=[middle_xp2 * 100, border_xp2 * 100],
           marker_color=color_XP2,
           text=[compute_inside_text(middle_xp2), compute_inside_text(border_xp2)],
           textposition='inside',
           textfont=dict(size=32, color='white'),
        error_y=dict(
            type='data',
            array=[SEM_middle_slices_agreement_XP2 * 100, SEM_border_slices_agreement_XP2 * 100],
            visible=True,
            color='black',
            thickness=2,
            width=5
        ) if display_SEM else None                      
)      
]

# Create the figure and update layout
fig = go.Figure(data=data)

# Add significance brackets with annotations
bracket_y_offset = 3  # Adjusts vertical spacing of brackets
stars_size = 40
annotations = []

if sig_middle != '' and display_stars:
    # p-values: Add middle slice significance bracket
    fig.add_shape(type="line", x0=-0.2, x1=0.2, y0=middle_xp2 * 100 + bracket_y_offset, y1=middle_xp2 * 100 + bracket_y_offset,
                line=dict(color="black", width=1.5))
annotations.append(dict(x=0, y=middle_xp2 * 100 + bracket_y_offset + 1, text=sig_middle, showarrow=False, font=dict(size=stars_size)))

if sig_border != '' and display_stars:
    # p-values: Add middle slice significance bracket
    fig.add_shape(type="line", x0=0.8, x1=1.2, y0=border_xp2 * 100 + bracket_y_offset, y1=border_xp2 * 100 + bracket_y_offset,
                line=dict(color="black", width=1.5))
annotations.append(dict(x=1, y=border_xp2 * 100 + bracket_y_offset + 1, text=sig_border, showarrow=False, font=dict(size=stars_size)))


# Update layout with annotations and styling
fig.update_layout(
    barmode='group',
    bargap=0.1,
    title={
        'text': f"% of agreement for middle and border slices",
        'x': 0.5,
        'xanchor': 'center',
        'font': {'size': 40}
    },
    width=1600,
    height=900,
    plot_bgcolor='#fafafa',
    yaxis=dict(title=dict(text='% of agreement', font=dict(family='Arial', size=32)),
        tickfont=dict(size=32),
        range=[20, 105]  # Adjust based on your data range
    ),
    xaxis=dict(title=dict(font=dict(family='Arial', size=32)),
        tickfont=dict(size=32),
    ),
    legend=dict(
        title_font_size=32,
        font=dict(size=32),
        y=-0.08,
        x=0.06,
        orientation='h'
    ),
    annotations=annotations if display_stars else None  # p-values
)

fig.write_image(os.path.join(plots_dir, plot_subdir, position_subdir, f'agreement_middle_vs_border_slices_{classif_method}_nucleus_level.png'))
fig.write_html(os.path.join(plots_dir, plot_subdir, position_subdir, f'agreement_middle_vs_border_slices_{classif_method}_nucleus_level.html'))
fig.write_image(os.path.join(plots_dir, plot_subdir, position_subdir, f'agreement_middle_vs_border_slices_{classif_method}_nucleus_level.svg'))

fig.show()

# %% [markdown]
# #### Nucleus-level - Assess variability between the 2 categories for each experiment

# %% [markdown]
# ##### Statistical tests

# %%
df_global_agreement[classif_method] = df_global_agreement[classif_method].astype('category')

agreement_by_category_XP1 = [df_middle_slices_agreement['%_agreement_XP1'], df_border_slices_agreement['%_agreement_XP1']]
agreement_by_category_XP2 = [df_middle_slices_agreement['%_agreement_XP2'], df_border_slices_agreement['%_agreement_XP2']]

stat_anova_XP1, pval_anova_XP1 = f_oneway(*agreement_by_category_XP1)
stat_kruskal_XP1, pval_kruskal_XP1 = kruskal(*agreement_by_category_XP1)

stat_anova_XP2, pval_anova_XP2 = f_oneway(*agreement_by_category_XP2)
stat_kruskal_XP2, pval_kruskal_XP2 = kruskal(*agreement_by_category_XP2)

ANOVA_text_XP1 = f'ANOVA (Expe 1) middle vs. border - F: {stat_anova_XP1:.2f}, p: {pval_anova_XP1:.2e}{pval_stars(pval_anova_XP1)}'
Kruskal_text_XP1 = f'Kruskal (Expe 1) middle vs. border - H: {stat_kruskal_XP1:.2f}, p: {pval_kruskal_XP1:.2e}{pval_stars(pval_kruskal_XP1)}'
ANOVA_text_XP2 = f'ANOVA (Expe 2) middle vs. border - F: {stat_anova_XP2:.2f}, p: {pval_anova_XP2:.2e}{pval_stars(pval_anova_XP2)}'
Kruskal_text_XP2 = f'Kruskal (Expe 2) middle vs. border - H: {stat_kruskal_XP2:.2f}, p: {pval_kruskal_XP2:.2e}{pval_stars(pval_kruskal_XP2)}'

print(ANOVA_text_XP1)
print(Kruskal_text_XP1)
print(ANOVA_text_XP2)
print(Kruskal_text_XP2)

# %% [markdown]
# ### Brightness

# %%
df_global_agreement_pivot_by_image_and_brightness = pd.pivot_table(df_global_agreement, values=['%_agreement_XP1', '%_agreement_XP2'], index=['image', 'brightness_category'], aggfunc='mean')
df_global_agreement_pivot_by_image_and_brightness

# %%
df_dark_slices_agreement = df_global_agreement[df_global_agreement['brightness_category']=='dark']
df_intermediate_bright_slices_agreement = df_global_agreement[df_global_agreement['brightness_category']=='intermediate']
df_bright_slices_agreement = df_global_agreement[df_global_agreement['brightness_category']=='bright']

print(f'----------- using brightness classif  -----------')
print(f'{len(df_dark_slices_agreement)} dark slices')
print(f'{len(df_intermediate_bright_slices_agreement)} intermediate slices')
print(f'{len(df_bright_slices_agreement)} bright slices')

# %% [markdown]
# #### Nucleus-level - Assess variability between XP1 and XP2 for each category: dark, intermediate, bright

# %%
# mean across all nuclei, each nucleus has the same weight
print('dark')
df_dark_slices_agreement[['%_agreement_XP1', '%_agreement_XP2']].mean()

# %%
# mean across all nuclei, each nucleus has the same weight
print('intermediate')
df_intermediate_bright_slices_agreement[['%_agreement_XP1', '%_agreement_XP2']].mean()

# %%
# mean across all nuclei, each nucleus has the same weight
print('bright')
df_bright_slices_agreement[['%_agreement_XP1', '%_agreement_XP2']].mean()

# %% [markdown]
# ##### Statistical tests

# %%
df_global_agreement['brightness_category'] = df_global_agreement['brightness_category'].astype('category')

agreement_by_expe_dark_slices = [df_dark_slices_agreement['%_agreement_XP1'], df_dark_slices_agreement['%_agreement_XP2']]
agreement_by_expe_intermediate_bright_slices = [df_intermediate_bright_slices_agreement['%_agreement_XP1'], df_intermediate_bright_slices_agreement['%_agreement_XP2']]
agreement_by_expe_bright_slices = [df_bright_slices_agreement['%_agreement_XP1'], df_bright_slices_agreement['%_agreement_XP2']]

stat_anova_dark, pval_anova_dark = f_oneway(*agreement_by_expe_dark_slices)
stat_kruskal_dark, pval_kruskal_dark = kruskal(*agreement_by_expe_dark_slices)
stat_anova_intermediate, pval_anova_intermediate = f_oneway(*agreement_by_expe_intermediate_bright_slices)
stat_kruskal_intermediate, pval_kruskal_intermediate = kruskal(*agreement_by_expe_intermediate_bright_slices)
stat_anova_bright, pval_anova_bright = f_oneway(*agreement_by_expe_bright_slices)
stat_kruskal_bright, pval_kruskal_bright = kruskal(*agreement_by_expe_bright_slices)

ANOVA_text_dark = f'ANOVA (dark slices) Expe 1 vs. Expe 2 - F: {stat_anova_dark:.2f}, p: {pval_anova_dark:.2e}{pval_stars(pval_anova_dark)}'
Kruskal_text_dark = f'Kruskal (dark slices) Expe 1 vs. Expe 2 - H: {stat_kruskal_dark:.2f}, p: {pval_kruskal_dark:.2e}{pval_stars(pval_kruskal_dark)}'
ANOVA_text_intermediate = f'ANOVA (intermediate bright slices) Expe 1 vs. Expe 2 - F: {stat_anova_intermediate:.2f}, p: {pval_anova_intermediate:.2e}{pval_stars(pval_anova_intermediate)}'
Kruskal_text_intermediate = f'Kruskal (intermediate bright slices) Expe 1 vs. Expe 2 - H: {stat_kruskal_intermediate:.2f}, p: {pval_kruskal_intermediate:.2e}{pval_stars(pval_kruskal_intermediate)}'
ANOVA_text_bright = f'ANOVA (bright slices) Expe 1 vs. Expe 2 - F: {stat_anova_bright:.2f}, p: {pval_anova_bright:.2e}{pval_stars(pval_anova_bright)}'
Kruskal_text_bright = f'Kruskal (bright slices) Expe 1 vs. Expe 2 - H: {stat_kruskal_bright:.2f}, p: {pval_kruskal_bright:.2e}{pval_stars(pval_kruskal_bright)}'

print(ANOVA_text_dark)
print(Kruskal_text_dark)
print(ANOVA_text_intermediate)
print(Kruskal_text_intermediate)
print(ANOVA_text_bright)
print(Kruskal_text_bright)

# save tests statistics in a text file
with open(os.path.join(plots_dir, plot_subdir, brightness_subdir, 'tests_agreement_dark_vs_bright_slices_nucleus_level.txt'), 'w') as f:
    f.write(f"Comparing % agreement in annotations between XP1 and XP2\n")
    f.write("Nucleus-level\n")
    f.write(f'{ANOVA_text_dark}\n')
    f.write(f'{Kruskal_text_dark}\n')
    f.write(f'{ANOVA_text_intermediate}\n')
    f.write(f'{Kruskal_text_intermediate}\n')
    f.write(f'{ANOVA_text_bright}\n')
    f.write(f'{Kruskal_text_bright}\n')

# %% [markdown]
# ##### SEM

# %%
std_dark_slices_agreement_XP1 = df_dark_slices_agreement[['%_agreement_XP1']].std().values[0]
SEM_dark_slices_agreement_XP1 = (std_dark_slices_agreement_XP1 / np.sqrt(len(df_dark_slices_agreement)))

std_intermediate_bright_slices_agreement_XP1 = df_intermediate_bright_slices_agreement[['%_agreement_XP1']].std().values[0]
SEM_intermediate_bright_slices_agreement_XP1 = (std_intermediate_bright_slices_agreement_XP1 / np.sqrt(len(df_intermediate_bright_slices_agreement)))

std_bright_slices_agreement_XP1 = df_bright_slices_agreement[['%_agreement_XP1']].std().values[0]
SEM_bright_slices_agreement_XP1 = (std_bright_slices_agreement_XP1 / np.sqrt(len(df_bright_slices_agreement)))

std_dark_slices_agreement_XP2 = df_dark_slices_agreement[['%_agreement_XP2']].std().values[0]
SEM_dark_slices_agreement_XP2 = (std_dark_slices_agreement_XP2 / np.sqrt(len(df_dark_slices_agreement)))

std_intermediate_bright_slices_agreement_XP2 = df_intermediate_bright_slices_agreement[['%_agreement_XP2']].std().values[0]
SEM_intermediate_bright_slices_agreement_XP2 = (std_intermediate_bright_slices_agreement_XP2 / np.sqrt(len(df_intermediate_bright_slices_agreement)))

std_bright_slices_agreement_XP2 = df_bright_slices_agreement[['%_agreement_XP2']].std().values[0]
SEM_bright_slices_agreement_XP2 = (std_bright_slices_agreement_XP2 / np.sqrt(len(df_bright_slices_agreement)))

print(f'\nSEM XP1 dark slices:{SEM_dark_slices_agreement_XP1}')
print(f'SEM XP1 intermediate bright slices:{SEM_intermediate_bright_slices_agreement_XP1}')
print(f'SEM XP1 bright slices:{SEM_bright_slices_agreement_XP1}')
print(f'SEM XP2 dark slices:{SEM_dark_slices_agreement_XP2}')
print(f'SEM XP2 intermediate bright slices:{SEM_intermediate_bright_slices_agreement_XP2}')
print(f'SEM XP2 bright slices:{SEM_bright_slices_agreement_XP2}')

with open(os.path.join(plots_dir, plot_subdir, brightness_subdir, f'SEM_agreement_XP1_vs_XP2_dark_vs_bright_slices_{classif_method}_nucleus_level.txt'), 'w') as f:

    f.write(f"Comparing % agreement in annotations between XP1 and XP2\n")
    f.write(f"Nucleus level\n")
    f.write(f'\n')
    f.write(f"XP1 - Dark slices:\n")
    f.write(f"std: {std_dark_slices_agreement_XP1:.2e}\n")
    f.write(f"SEM: {SEM_dark_slices_agreement_XP1:.2e}\n")
    f.write(f'\n')
    f.write(f"XP1 - Intermediate Bright slices:\n")
    f.write(f"std: {std_intermediate_bright_slices_agreement_XP1:.2e}\n")
    f.write(f"SEM: {SEM_intermediate_bright_slices_agreement_XP1:.2e}\n")
    f.write(f'\n')
    f.write(f"XP1 - Bright slices:\n")
    f.write(f"std: {std_bright_slices_agreement_XP1:.2e}\n")
    f.write(f"SEM: {SEM_bright_slices_agreement_XP1:.2e}\n")
    f.write(f'\n')
    f.write(f"XP2 - Dark slices:\n")
    f.write(f"std: {std_dark_slices_agreement_XP2:.2e}\n")
    f.write(f"SEM: {SEM_dark_slices_agreement_XP2:.2e}\n")
    f.write(f'\n')
    f.write(f"XP2 - Intermediate Bright slices:\n")
    f.write(f"std: {std_intermediate_bright_slices_agreement_XP2:.2e}\n")
    f.write(f"SEM: {SEM_intermediate_bright_slices_agreement_XP2:.2e}\n")
    f.write(f'\n')
    f.write(f"XP2 - Bright slices:\n")
    f.write(f"std: {std_bright_slices_agreement_XP2:.2e}\n")
    f.write(f"SEM: {SEM_bright_slices_agreement_XP2:.2e}\n")

# %% [markdown]
# ##### Plot

# %%
dark_xp1, dark_xp2 = df_dark_slices_agreement[['%_agreement_XP1']].mean().values[0], df_dark_slices_agreement[['%_agreement_XP2']].mean().values[0]
intermediate_xp1, intermediate_xp2 = df_intermediate_bright_slices_agreement[['%_agreement_XP1']].mean().values[0], df_intermediate_bright_slices_agreement[['%_agreement_XP2']].mean().values[0]
bright_xp1, bright_xp2 = df_bright_slices_agreement[['%_agreement_XP1']].mean().values[0], df_bright_slices_agreement[['%_agreement_XP2']].mean().values[0]

# p-values:  significance markers
sig_dark = pval_stars(pval_kruskal_dark)
sig_intermediate = pval_stars(pval_kruskal_intermediate)
sig_bright = pval_stars(pval_kruskal_bright)

# Create bar data, grouping by XP1 and XP2 with minimal space between middle and border bars
def compute_inside_text(val):
    return f"{str(np.round(100 * val, 1))}%"

data = [
    go.Bar(name=name_XP1,
           x=['Dark slices', 'Intermediate slices', 'Bright slices'],
           y=[dark_xp1 * 100, intermediate_xp1 * 100, bright_xp1 * 100],
           marker_color=color_XP1,
           text=[compute_inside_text(dark_xp1), compute_inside_text(intermediate_xp1), compute_inside_text(bright_xp1)],
           textposition='inside',
           textfont=dict(size=32, color='white'),
        error_y=dict(
            type='data',
            array=[SEM_dark_slices_agreement_XP1 * 100, SEM_intermediate_bright_slices_agreement_XP1 * 100, SEM_bright_slices_agreement_XP1 * 100],
            visible=True,
            color='black',
            thickness=2,
            width=5
        ) if display_SEM else None      
           ),
    go.Bar(name=name_XP2,
           x=['Dark slices', 'Intermediate slices', 'Bright slices'],
           y=[dark_xp2 * 100, intermediate_xp2 * 100, bright_xp2 * 100],
           marker_color=color_XP2,
           text=[compute_inside_text(dark_xp2), compute_inside_text(intermediate_xp2), compute_inside_text(bright_xp2)],
           textposition='inside',
           textfont=dict(size=32, color='white'),
            error_y=dict(
                type='data',
                array=[SEM_dark_slices_agreement_XP2 * 100, SEM_intermediate_bright_slices_agreement_XP2 * 100, SEM_bright_slices_agreement_XP2 * 100],
                visible=True,
                color='black',
                thickness=2,
                width=5
            ) if display_SEM else None
           )
]

# Create the figure and update layout
fig = go.Figure(data=data) 

# Add significance brackets with annotations
bracket_y_offset = 3  # Adjusts vertical spacing of brackets
stars_size = 40
annotations = []

if sig_dark != '' and display_stars:
    # p-values: Add dark slice significance bracket
    fig.add_shape(type="line", x0=-0.2, x1=0.2, y0=dark_xp2 * 100 + bracket_y_offset, y1=dark_xp2 * 100 + bracket_y_offset,
                line=dict(color="black", width=1.5))
annotations.append(dict(x=0, y=dark_xp2 * 100 + bracket_y_offset + 1, text=sig_dark, showarrow=False, font=dict(size=stars_size)))

if sig_intermediate != '' and display_stars:
    # p-values: Add intermediate slice significance bracket
    fig.add_shape(type="line", x0=0.8, x1=1.2, y0=intermediate_xp2 * 100 + bracket_y_offset, y1=intermediate_xp2 * 100 + bracket_y_offset,
                line=dict(color="black", width=1.5))
annotations.append(dict(x=1, y=intermediate_xp2 * 100 + bracket_y_offset + 1, text=sig_intermediate, showarrow=False, font=dict(size=stars_size)))

if sig_bright != '' and display_stars:
    # p-values: Add bright slice significance bracket
    fig.add_shape(type="line", x0=1.8, x1=2.2, y0=bright_xp2 * 100 + bracket_y_offset, y1=bright_xp2 * 100 + bracket_y_offset,
                line=dict(color="black", width=1.5))
annotations.append(dict(x=2, y=bright_xp2 * 100 + bracket_y_offset + 1, text=sig_bright, showarrow=False, font=dict(size=stars_size))) 


# Update layout with adjusted y-axis range, colors, and reduced gap between groups
fig.update_layout(
    barmode='group',
    bargap=0.1,  # Slight gap between middle and border slice groups
    title={
        'text': f"% of agreement for slice brightness levels",
        'x': 0.5,
        'xanchor': 'center',
        'font': {'size': 40}
    },
    width=1600,
    height=900,
    plot_bgcolor='#fafafa',
    yaxis=dict(
        title=dict(text='% of agreement', font=dict(family='Arial', size=32)),
        tickfont=dict(size=32),
        range=[20, 100]  # Y-axis scaled from 0 to 1 as per requirement
    ),
    xaxis=dict(
        title=dict(font=dict(family='Arial', size=32)),
        tickfont=dict(size=32),
    ),
    legend=dict(
        title_font_size=32,
        font=dict(size=32),
        y=-0.08,
        x=0.06,
        orientation='h'
    ),
    annotations=annotations if display_stars else None  # p-values
) 


fig.show()

# save png and html
fig.write_image(os.path.join(plots_dir, plot_subdir, brightness_subdir, 'agreement_XP1_vs_XP2_dark_vs_bright_slices_nucleus_level.png'))
fig.write_html(os.path.join(plots_dir, plot_subdir, brightness_subdir, 'agreement_XP1_vs_XP2_dark_vs_bright_slices_nucleus_level.html'))
fig.write_image(os.path.join(plots_dir, plot_subdir, brightness_subdir, 'agreement_XP1_vs_XP2_dark_vs_bright_slices_nucleus_level.svg'))

# %% [markdown]
# #### Nucleus-level - Assess variability between all 3 categories for each experiment

# %% [markdown]
# ##### Statistical tests

# %%
df_global_agreement['brightness_category'] = df_global_agreement['brightness_category'].astype('category')

agreement_by_category_XP1 = [df_dark_slices_agreement['%_agreement_XP1'], df_intermediate_bright_slices_agreement['%_agreement_XP1'], df_bright_slices_agreement['%_agreement_XP1']]
agreement_by_category_XP2 = [df_dark_slices_agreement['%_agreement_XP2'], df_intermediate_bright_slices_agreement['%_agreement_XP2'], df_bright_slices_agreement['%_agreement_XP2']]

stat_anova_XP1, pval_anova_XP1 = f_oneway(*agreement_by_category_XP1)
stat_kruskal_XP1, pval_kruskal_XP1 = kruskal(*agreement_by_category_XP1)

stat_anova_XP2, pval_anova_XP2 = f_oneway(*agreement_by_category_XP2)
stat_kruskal_XP2, pval_kruskal_XP2 = kruskal(*agreement_by_category_XP2)

ANOVA_text_XP1 = f'ANOVA (Expe 1) dark vs. intermediate vs. bright - F: {stat_anova_XP1:.2f}, p: {pval_anova_XP1:.2e}{pval_stars(pval_anova_XP1)}'
Kruskal_text_XP1 = f'Kruskal (Expe 1) dark vs. intermediate vs. bright - H: {stat_kruskal_XP1:.2f}, p: {pval_kruskal_XP1:.2e}{pval_stars(pval_kruskal_XP1)}'
ANOVA_text_XP2 = f'ANOVA (Expe 2) dark vs. intermediate vs. bright - F: {stat_anova_XP2:.2f}, p: {pval_anova_XP2:.2e}{pval_stars(pval_anova_XP2)}'
Kruskal_text_XP2 = f'Kruskal (Expe 2) dark vs. intermediate vs. bright - H: {stat_kruskal_XP2:.2f}, p: {pval_kruskal_XP2:.2e}{pval_stars(pval_kruskal_XP2)}'

print(ANOVA_text_XP1)
print(Kruskal_text_XP1)
print(ANOVA_text_XP2)
print(Kruskal_text_XP2)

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
# Sort values and calculate rolling average with a window size
window_size = 30
df_for_brightness_line_plot = df_global_agreement[['mean_brightness', '%_agreement_XP1', '%_agreement_XP2']].sort_values(by='mean_brightness')
df_for_brightness_line_plot = df_for_brightness_line_plot.sort_values(by='mean_brightness')
df_for_brightness_line_plot['XP1_smooth'] = df_for_brightness_line_plot['%_agreement_XP1'].rolling(window=window_size, min_periods=1).mean()
df_for_brightness_line_plot['XP2_smooth'] = df_for_brightness_line_plot['%_agreement_XP2'].rolling(window=window_size, min_periods=1).mean()

# Plot the smoothed line plot
fig = go.Figure()

fig.add_trace(go.Scatter(x=df_for_brightness_line_plot['mean_brightness'], y=df_for_brightness_line_plot['XP1_smooth'],
                         mode='lines', name='XP1 smoothed % agreement', line=dict(color=color_XP1)))

fig.add_trace(go.Scatter(x=df_for_brightness_line_plot['mean_brightness'], y=df_for_brightness_line_plot['XP2_smooth'],
                         mode='lines', name='XP2 smoothed % agreement', line=dict(color=color_XP2)))

# Layout updates
fig.update_layout(
    title={
        'text': f"<b>Smoothed % of agreement between annotators by nuclei image brightness</b>",
        'x': 0.5,
        'xanchor': 'center',
        'font': {'family': 'Arial', 'size': 24}
    },    
    xaxis=dict(title=dict(text='Mean brightness', font=dict(family='Arial', size=32)),
        tickfont=dict(family='Arial', size=18),
        range=[0, 150],
        showgrid=True,
        gridcolor="#d3d3d3"        
    ),
    yaxis=dict(
        title=dict(text='% agreement', font=dict(family='Arial', size=32)),
        tickfont=dict(family='Arial', size=18),
        range=[0.1, 1],
        showgrid=True,
        gridcolor="#d3d3d3"
        
    ),
    legend=dict(
        # title_font=dict(family='Arial', size=18),
        font=dict(family='Arial', size=22),
        y=-0.14,
        x=0.22,
        orientation='h'
    ),    
    width=1400,
    height=800,
)

fig.show()

# save png and html
fig.write_image(os.path.join(plots_dir, plot_subdir, brightness_subdir, 'agreement_smoothed_brightness.png'))
fig.write_html(os.path.join(plots_dir, plot_subdir, brightness_subdir, 'agreement_smoothed_brightness.html'))
fig.write_image(os.path.join(plots_dir, plot_subdir, brightness_subdir, 'agreement_smoothed_brightness.svg'))

# %%



