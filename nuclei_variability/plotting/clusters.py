"""2D and 3D plots of clustered annotations."""
import os

import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.express as px
from PIL import Image

from ..data_io import ensure_dir, load_image_stack, save_figure


def clusters_2D_plot(expe_name, img_nb, img, df_image, height, width, origin_size, color_map, display, clustering_method, output_dir, outliers):

    for slice_value in sorted(df_image['Slice'].unique()):

        # Filter data for the current slice
        df_slice = df_image[df_image['Slice'] == slice_value]
        
        # Create a 2D scatter plot for this slice with the color map applied
        fig = px.scatter(df_slice, 
                        x='X', y='Y', 
                        color='cluster',
                        title=f'Slice {slice_value} - clustered with {clustering_method}<br>{expe_name} - Image {img_nb}',  # overridden by update_layout below, but px also sets the top margin from it
                        height=height, width=width,
                        opacity=0.8,
                        color_discrete_map=color_map)  # Apply consistent color map
        
        # Update layout settings specific to this 2D plot
        fig.update_layout(
            title={'text': f'<b>3D representation of all participants clicks<br>Image {img_nb} - Slice {slice_value} - {expe_name}</b>',  # Clustered with {clustering_method} 
                'x': 0.5, 'xanchor': 'center', 'font': {'family': 'Arial', 'size': 20}},
            xaxis=dict(range=[-10, origin_size + 10], title=dict(text="X", font=dict(family='Arial', size=22)), showgrid=False, tickfont=dict(family='Arial', size=14)),  # X-axis range
            yaxis=dict(range=[origin_size + 10, -10], title=dict(text="Y", font=dict(family='Arial', size=22)), showgrid=False, tickfont=dict(family='Arial', size=14)),  # Y-axis range, reversed
            legend_title_text='Clusters',  # Legend title
            legend=dict(
                itemsizing='constant',  # Make legend items evenly spaced
                title_font=dict(family='Arial', size=18),  # Font for legend title
                font=dict(family='Arial', size=16)  # Font for legend items
            )
        )       

        slice_img = Image.fromarray(img[slice_value])

        fig.add_layout_image(
            dict(
                source=slice_img,
                xref="x",
                yref="y",
                x=0,  # Position image at the origin
                y=0,  # Position to match the coordinate system
                sizex=origin_size,
                sizey=origin_size,
                sizing="stretch",
                opacity=1.,
                layer="below"  # Position the image below the scatter plot
            )
        )    
        
        # Show or save the figure for each slice
        if display:
            fig.show()

        if output_dir is not None:
            suffix = '' if outliers else '_no_outliers'
            save_figure(fig, os.path.join(output_dir, f'{img_nb}_slice_{slice_value}_{clustering_method}_2D_representation_clusters{suffix}'), formats=('png', 'svg'))


def clusters_3D_plot(expe_name, img_nb, df_image, height, width, origin_size, color_map, display, clustering_method, output_dir, outliers):

    fig = px.scatter_3d(df_image,
                        z='Slice', y='X', x='Y',
                        color=df_image['cluster'],
                        color_discrete_map=color_map,
                        height=height, width=width, opacity = 1)

    fig.update_layout(
        title={'text': f'<b>3D representation of all participants clicks<br>Image {img_nb} - {expe_name}</b>', 'x': 0.5, 'xanchor': 'center', 'font': {'family': 'Arial', 'size': 20}},
    )

    fig.update_layout(
        legend_title_text='Clusters',  # Change legend title to 'Clusters'
        legend=dict(
            itemsizing='constant',  # Make legend items evenly spaced
            title_font=dict(family='Arial', size=18),  # Font for legend title
            font=dict(family='Arial', size=16)  # Font for legend items
        )
    )

    fig.update_layout(
        scene=dict(
            xaxis=dict(
                range=[origin_size+10, -10],
                showbackground=True,
                backgroundcolor="#e8e8e8",
                showgrid=True,
                gridcolor="white",
                zeroline=True,
                zerolinecolor="black",
                showline=True,
                linecolor="black",
                linewidth=2,
                ticks="outside",
                tickwidth=2,
                title=dict(font=dict(family='Arial', size=22)),
                tickfont=dict(family='Arial', size=14)
            ),
            yaxis=dict(
                range=[origin_size+10, -10],
                showbackground=True,
                backgroundcolor="#e8e8e8",
                showgrid=True,
                gridcolor="white",
                zeroline=True,
                zerolinecolor="black",
                showline=True,
                linecolor="black",
                linewidth=2,
                ticks="outside",
                tickwidth=2,
                title=dict(font=dict(family='Arial', size=22)),
                tickfont=dict(family='Arial', size=14)                
            ),
            zaxis=dict(
                range=[df_image['Slice'].max() + 0.5, df_image['Slice'].min() - 0.5],
                showbackground=True,
                backgroundcolor="#e8e8e8",
                showgrid=True,
                gridcolor="white",
                zeroline=True,
                zerolinecolor="black",
                showline=True,
                linecolor="black",
                linewidth=2,
                ticks="outside",
                tickwidth=2,
                title=dict(font=dict(family='Arial', size=22)),
                tickfont=dict(family='Arial', size=14)                
            ),
            camera=dict(
                eye=dict(x=0., y=0., z=2)
            )
        )
    )

    if display:
        fig.show()

    if output_dir is not None:
        suffix = '' if outliers else '_no_outliers'
        save_figure(fig, os.path.join(output_dir, f'{img_nb}_{clustering_method}_3D_representation_clusters{suffix}'))  # output_dir: plots_dir_3D


def plot_clusters(expe, expe_path, expe_name, plots_dir, images_dir, images_to_keep, imgs_meta, clustering_method):

    clustered_labels_dir = 'clustered_labels'

    expe_dirname = f'experiment_{expe}' if expe in [1, 2] else 'both_experiments'

    plots_dir_3D = ensure_dir(os.path.join(plots_dir, '3D_representation_clusters', expe_dirname, 'HDBSCAN'))
    plots_dir_2D = ensure_dir(os.path.join(plots_dir, '2D_representation_clusters', expe_dirname, 'HDBSCAN'))

    for img_nb in images_to_keep:

        df_image = pd.read_csv(os.path.join(expe_path, clustered_labels_dir, f'{img_nb}_Clusters_HDBSCAN.csv'), sep=';')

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
        img, original_size = load_image_stack(img_nb, imgs_meta, images_dir)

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
