"""Plots of annotated nucleus counts per image / participant."""
import math
import os

import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from ..config import COLOR_XP1, COLOR_XP2, NAME_XP1, NAME_XP2
from ..data_io import save_figure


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
  fig.update_layout(title={'text': f'Number of annotated nuclei by image by participant - experiment {expe}', 'x': 0.5, 'xanchor': 'center', 'font': {'size': 24}},
                    xaxis_title="Participants",
                    yaxis_title="Number of annotated nuclei",
                    width=1800,
                    height=900,
                    xaxis=dict(
                        title=dict(text= 'Image', font=dict(family='Arial', size=16)),
                        tickfont=dict(size=16),
                        tickvals=images,    # Use the 'images' array to explicitly set all tick values
                        ticktext=[f'image {str(image)}' for image in images],  # Convert them to strings if needed
                        type='category',
                        range=[-0.5, len(images)-0.5],
                    ),
                    yaxis=dict(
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
  save_figure(fig, os.path.join(plots_dir, plot_subdir, f'nb_nuclei_per_image_per_participant_dot_experiment_{expe}'))


def plot_nucl_count_per_image_per_participant_both_experiments(df_sum_nucl, participants_XP1, participants_XP2, participant_colors, plots_dir, plot_subdir, display=False):
    yaxis_max_all = df_sum_nucl[['nb_nuclei_XP1', 'nb_nuclei_XP2']].max().max()
    yaxis_max_all = math.ceil(yaxis_max_all / 10) * 10
    for expe in [1, 2]:
        participants_XP = participants_XP1 if expe == 1 else participants_XP2
        plot_nucl_count_per_image_per_participant(df_sum_nucl, expe, participants_XP, participant_colors, plots_dir, plot_subdir, yaxis_max_all, display=display)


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


def plot_agg_nucl_count_per_image(x_values, y1_values, y2_values, metric, plots_dir, plot_subdir, display=True):

    plot_title = f'Mean number of annotated nuclei by image' if metric == 'mean' else f'Coefficient of variation (%) of number of annotated nuclei by image'

    # Create the bar chart with two bars per image, one for experiment 1 and one for experiment 2
    data = [
        go.Bar(name=NAME_XP1,
            x=x_values,
            y=y1_values, 
            marker_color=COLOR_XP1,
            text=[f"{str(int(np.round(x, 0)))}%" if metric == 'cv' else int(x)for x in y1_values],
            textposition='inside',
            textfont=dict(size=32, color='white'),
            textangle=270           
            ),
        go.Bar(name=NAME_XP2,
            x=x_values,
            y=y2_values,
            marker_color=COLOR_XP2,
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
    save_figure(fig, os.path.join(plots_dir, plot_subdir, f'{metric}_nb_nuclei_per_image_experiment_1_experiment_2_all_participants'))
