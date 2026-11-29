
import os
import pandas as pd
import numpy as np
from PIL import Image

import plotly.express as px
import plotly.graph_objects as go
import plotly.colors as pc


import hdbscan
import pandas as pd
from scipy.spatial.distance import cdist


def enforce_slice_constraints(df_clustered, max_annotations_per_slice, min_cluster_size, min_samples):

    clusters_with_constraints_FINAL = pd.DataFrame(columns=df_clustered.columns)

    for cluster_id in np.unique(df_clustered['cluster']):

        clusters_with_constraints_tmp = pd.DataFrame(columns=df_clustered.columns)
        clusters_with_constraints_cluster = pd.DataFrame(columns=df_clustered.columns)
        centroids_list = []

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

            clusters_with_constraints_tmp = pd.concat([clusters_with_constraints_tmp, df_slice], axis=0)
            centroids_df = df_slice.pivot_table(index='subcluster', values=['Y', 'X'], aggfunc='mean')[['Y', 'X']]
            centroids_df['subcluster'] = centroids_df.index.get_level_values(0)
            centroids_df = centroids_df.reset_index(drop=True)
            # centroids_df = centroids_df[centroids_df.subcluster != -1]
            centroids_list.append(centroids_df)
            
        # Once all slices have been processed, merge the centroids

        # process
        clusters_with_constraints_tmp = clusters_with_constraints_tmp.sort_values(by=['Slice', 'subcluster'])
        clusters_with_constraints_tmp.subcluster = clusters_with_constraints_tmp.subcluster.astype(int)
        # clusters_with_constraints_tmp.head()

        # check if next step needed
        if len(np.unique(clusters_with_constraints_tmp['subcluster'])) > 1:

            # slice 0 reference centroid(s)
            reference_slice = 0
            reference_centroids = centroids_list[reference_slice]
            reference_centroids.subcluster = [f'{int(x)}' for x in reference_centroids.subcluster]
            reference_centroids_arr = reference_centroids[['Y', 'X']].values

            df_slice = clusters_with_constraints_tmp[clusters_with_constraints_tmp.Slice == all_slice_nums[0]]
            df_slice['subcluster'] = [int(x) for x in df_slice['subcluster']]
            clusters_with_constraints_cluster = pd.concat([clusters_with_constraints_cluster, df_slice], axis=0)


            for slice_id, slice_value in enumerate(all_slice_nums[1:]):

                df_slice = clusters_with_constraints_tmp[clusters_with_constraints_tmp.Slice == slice_value]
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
                    closest_ref_cluster = list(np.argmin(distances, axis=0))  # pour chaque point du df courant, renvoie l'indice du df de référence
                    closest_ref_cluster = [list(reference_centroids.subcluster)[ind_] for ind_ in list(np.argmin(distances, axis=0))]
                    replace_mapping = dict(zip(centroids_to_test_old_names, closest_ref_cluster))
                    df_slice['subcluster'] = df_slice['subcluster'].map(lambda x: replace_mapping.get(x, x))

                df_slice['subcluster'] = df_slice['subcluster'].astype(int)

                # update reference centroids
                reference_slice = slice_id + 1
                reference_centroids = centroids_list[reference_slice]
                replace_mapping_centroids_df = dict(zip([int(x) for x in centroids_to_test_old_names],
                                                        [int(x) for x in closest_ref_cluster]))
                reference_centroids['subcluster'] = reference_centroids['subcluster'].map(lambda x: replace_mapping_centroids_df.get(x, x))
                reference_centroids_arr = reference_centroids[['Y', 'X']].values                        

                clusters_with_constraints_cluster = pd.concat([clusters_with_constraints_cluster, df_slice], axis=0)

        else:
            clusters_with_constraints_cluster = pd.concat([clusters_with_constraints_cluster, clusters_with_constraints_tmp], axis=0)

        clusters_with_constraints_FINAL = pd.concat([clusters_with_constraints_FINAL, clusters_with_constraints_cluster], axis=0)

    # clusters_with_constraints_FINAL = clusters_with_constraints_FINAL[clusters_with_constraints_FINAL.subcluster != -1]  ###

    return clusters_with_constraints_FINAL


def check_outliers(df_image, outliers_ixs, outliers_min_dist):

    for ix in outliers_ixs:
        Z_tmp, Y_tmp, X_tmp = df_image.loc[ix][['Slice', 'Y', 'X']]
        df_to_compare = df_image[(df_image.Slice == Z_tmp) & (df_image.cluster_init != -1)]  #init
        # df_to_compare = df_image[df_image.cluster_init != -1]
        to_compare_arr = df_to_compare[['Y', 'X']].values.astype(np.float64)
        distances = cdist(to_compare_arr, np.array([[Y_tmp, X_tmp]]))
        min_ = np.min(distances)
        if min_ < outliers_min_dist:
            closest = np.argmin(distances)
            closest_cluster = df_to_compare.iloc[closest]['cluster']
            df_image.loc[ix, 'cluster'] = closest_cluster
            df_image.loc[ix, 'cluster_init'] = int(closest_cluster)

    return df_image



def clusters_2D_plot(expe_name, img_nb, img, df_image, height, width, origin_size, color_map, display, clustering_method, output_dir, outliers):

    for slice_value in sorted(df_image['Slice'].unique()):

        # Filter data for the current slice
        df_slice = df_image[df_image['Slice'] == slice_value]
        
        # Create a 2D scatter plot for this slice with the color map applied
        fig = px.scatter(df_slice, 
                        x='X', y='Y', 
                        color='cluster',
                        title=f'Slice {slice_value} - clustered with {clustering_method}<br>{expe_name} - Image {img_nb}',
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
            if outliers:
                fig.write_image(os.path.join(output_dir, f'{img_nb}_slice_{clustering_method}_{slice_value}_2D_representation_clusters.png'))
                fig.write_image(os.path.join(output_dir, f'{img_nb}_slice_{clustering_method}_{slice_value}_2D_representation_clusters.svg'))
            else:
                fig.write_image(os.path.join(output_dir, f'{img_nb}_slice_{clustering_method}_{slice_value}_2D_representation_clusters_no_outliers.png'))
                fig.write_image(os.path.join(output_dir, f'{img_nb}_slice_{clustering_method}_{slice_value}_2D_representation_clusters_no_outliers.svg'))                


def clusters_3D_plot(expe_name, img_nb, df_image, height, width, origin_size, color_map, display, clustering_method, output_dir, outliers):

    fig = px.scatter_3d(df_image,
                        z='Slice', y='X', x='Y',
                        color=df_image['cluster'],
                        color_discrete_map=color_map,
                        height=height, width=width, opacity = 1)

    fig.update_layout(
        title={'text': f'<b>3D representation of all participants clicks<br>Image {img_nb} - {expe_name}</b>', 'x': 0.5, 'xanchor': 'center', 'font': {'family': 'Arial', 'size': 20}},  # <br>Clustered with {clustering_method}    
        scene=dict(
            xaxis=dict(range=[origin_size+10, -10]),  # Reverse X axis
            yaxis=dict(range=[origin_size+10, -10]),  # Keep Y axis as is
            zaxis=dict(range=[df_image['Slice'].max() + 0.5, df_image['Slice'].min() - 0.5]),  # Reverse Z axis
            camera=dict(
                eye=dict(x=0., y=0., z=2)  # Adjust to keep Z slightly angled and Y vertical
            )
        )
    )

    # fig.update_layout(
    #     legend_title_text='Clusters',  # Change legend title to 'Clusters'
    #     legend=dict(itemsizing='constant')  # Make legend items evenly spaced
    # )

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
        if outliers:
            fig.write_image(os.path.join(output_dir, f'{img_nb}_{clustering_method}_3D_representation_clusters.png'))  # output_dir: plots_dir_3D
            fig.write_html(os.path.join(output_dir, f'{img_nb}_{clustering_method}_3D_representation_clusters.html'))
            fig.write_image(os.path.join(output_dir, f'{img_nb}_{clustering_method}_3D_representation_clusters.svg'))
        else:
            fig.write_image(os.path.join(output_dir, f'{img_nb}_{clustering_method}_3D_representation_clusters_no_outliers.png'))  # output_dir: plots_dir_3D
            fig.write_html(os.path.join(output_dir, f'{img_nb}_{clustering_method}_3D_representation_clusters_no_outliers.html'))
            fig.write_image(os.path.join(output_dir, f'{img_nb}_{clustering_method}_3D_representation_clusters_no_outliers.svg'))            




def compute_slice_position(row):

    # DEFAULT
    # If 4 slices or less: all middle
    # If 5 or 6 slices: 2 border slices (first and last)
    # If 7 or more slices: 4 border slices (first 2 and last 2)
    # A FAIRE : basé sur le nombre de participants qui ont annoté ? (pas sûr)
    # A FAIRE : luminosité

    nb_slices = row['nb_slices']
    slice_min = row['Slice_min']
    slice_max = row['Slice_max']
    current_slice = row['Slice']
    
    if nb_slices <= 4:
        return 'middle'
    elif 5 <= nb_slices <= 6:
        if current_slice == slice_min or current_slice == slice_max:
            return 'border'
        else:
            return 'middle'
    elif nb_slices >= 7:
        if current_slice in [slice_min, slice_min + 1, slice_max - 1, slice_max]:
            return 'border'
        else:
            return 'middle'
        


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


def compute_inside_text(val):
    return f"{str(np.round(100 * val, 1))}%"
