"""Raw annotation files: participants table, cleaned labels and nucleus counts."""
import ast
import os

import pandas as pd


def parse_label_filename(fname):
    """'Participant-A_12.csv' -> ('Participant-A', 12)"""
    participant, img_nb = os.path.splitext(fname)[0].split('_')
    return participant, int(img_nb)


def get_participants_images(XP_path, raw_labels_dir='raw_labels'):
    """List (participant, image) pairs annotated in an experiment folder, with a column XP<n> set to 1 (n = last character of XP_path)."""

    labels_dir_XP = os.path.join(XP_path, raw_labels_dir)
    participants_images_XP = [parse_label_filename(filename) for filename in os.listdir(labels_dir_XP)]
    
    df_participants_images_XP = pd.DataFrame(participants_images_XP, columns=['participant', 'image'])
    df_participants_images_XP = df_participants_images_XP.sort_values(['participant', 'image'])
    df_participants_images_XP[f'XP{int(XP_path[-1])}'] = 1
    df_participants_images_XP = df_participants_images_XP.reset_index(drop=True)

    participants_names = list(df_participants_images_XP.participant.unique())
    print(f'{len(participants_names)} participants in XP{int(XP_path[-1])}: {participants_names}')
    
    return df_participants_images_XP


def get_nucl_count(expe, XP_path, imgs_meta, raw_labels_dir='raw_labels', usable_labels_dir = 'usable_labels', lag=5):
    """Clean the raw annotation files of one experiment and count nuclei per participant / image / slice.

    Writes the cleaned labels to <XP_path>/<usable_labels_dir>/<participant>_<image>.csv and the counts to
    <XP_path>/nucl_count_experiment_<expe>.csv. Files that cannot be processed are skipped with a printed warning.
    """

    labels_dir_XP = os.path.join(XP_path, raw_labels_dir)
    fnames = os.listdir(labels_dir_XP)

    df_nucl_count = pd.DataFrame(columns=['participant', 'image', 'slice', 'nb_nuclei'])
    df_nucl_count_parts = [df_nucl_count]

    for id_, fname in enumerate(fnames):

        participant, img_nb = None, None  # defined for the warning below, in case the file name cannot be parsed

        try:

            df = pd.read_csv(os.path.join(labels_dir_XP, fname))
            participant, img_nb = parse_label_filename(fname)

            meta = imgs_meta[imgs_meta.image == img_nb].iloc[0]

            nb_slices = meta['nb_slices']
            UL_corner_y = meta['UL_corner_y']
            UL_corner_x = meta['UL_corner_x']
            BR_corner_y = meta['BR_corner_y']
            BR_corner_x = meta['BR_corner_x']

            if 'Slice' in df.columns and 'Ch' in df.columns:
                df = df[df.Slice == 0]
                df = df.drop(columns='Slice')
                df = df.rename(columns={'Ch': 'Slice'})
            if 'Ch' in df.columns:
                df = df.rename(columns={'Ch': 'Slice'})
            if img_nb == 1:
                df['Slice'] = 1    

            # replace slices names
            default_slices_order = list(range(1, nb_slices + 1))
            if expe == 1:
                new_slices_order = [int(x) for x in ast.literal_eval(meta['slice_order_XP1'])]
            else:
                new_slices_order = list(range(nb_slices))
            df['Slice'] = df['Slice'].replace(default_slices_order, new_slices_order)             

            # filter df to keep only nuclei within the image boundaries (with a defined lag)
            filtered_df = df[(df.X >= UL_corner_x - lag) & (df.X <= BR_corner_x + lag) & (df.Y >= UL_corner_y - lag) & (df.Y <= BR_corner_y + lag)]

            # process
            filtered_df = filtered_df.drop_duplicates(subset=['X', 'Y', 'Slice']).reset_index(drop=True)
            filtered_df = filtered_df[[' ', 'X', 'Y', 'Slice']]
            filtered_df = filtered_df.rename(columns={' ':'Nucleus'})
            filtered_df.Nucleus = list(range(1, len(filtered_df.Nucleus) + 1))

            # save filtered_df to usable_labels
            filtered_df.to_csv(os.path.join(XP_path, usable_labels_dir, f'{participant}_{img_nb}.csv'), index=False, sep=';')

            # nucl_count df
            nuclei_per_slice = filtered_df.groupby('Slice')['Nucleus'].count()
            df_nucl_count_tmp = pd.DataFrame({'participant': participant,
                                              'image': img_nb,
                                              'slice': nuclei_per_slice.index,
                                              'nb_nuclei': nuclei_per_slice.values})

            # add to df_nucl_count
            df_nucl_count_parts.append(df_nucl_count_tmp)

        except Exception:
            print(f'WARNING with image {img_nb} --- annotated by: {participant} --- id {id_}')

    # sort df_nucl_count and save
    df_nucl_count = pd.concat(df_nucl_count_parts, axis=0).reset_index(drop=True)
    df_nucl_count['image'] = df_nucl_count['image'].astype(int)
    df_nucl_count['slice'] = df_nucl_count['slice'].astype(int)
    df_nucl_count = df_nucl_count.sort_values(by=['participant', 'image', 'slice']).reset_index(drop=True)

    df_nucl_count.to_csv(os.path.join(XP_path, f'nucl_count_experiment_{expe}.csv'), index=False, sep=';')

    return df_nucl_count


def get_usable_labels_df(expe_path, usable_labels_dir='usable_labels'):
    """Gather all cleaned label files of an experiment into one table, saved to <expe_path>/usable_labels_all.csv."""

    usable_labels_fnames = os.listdir(os.path.join(expe_path, usable_labels_dir))

    # init df
    df_annot_parts = [pd.DataFrame(columns=['participant', 'image', 'Slice', 'X', 'Y'])]

    for fname in usable_labels_fnames:
        participant, img_nb = parse_label_filename(fname)
        df = pd.read_csv(os.path.join(expe_path, usable_labels_dir, fname), sep=';')
        df['participant'] = participant
        df['image'] = img_nb
        df = df[['participant', 'image', 'Slice', 'X', 'Y']]
        df_annot_parts.append(df)

    # save to  expe_path
    df_annot_all = pd.concat(df_annot_parts, axis=0).reset_index(drop=True)
    df_annot_all = df_annot_all.sort_values(by=['participant', 'image', 'Slice']).reset_index(drop=True)
    df_annot_all.to_csv(os.path.join(expe_path, 'usable_labels_all.csv'), index=False, sep=';')

    return df_annot_all
