"""Plots of the % of agreement between annotators, by category of nucleus slice."""
import plotly.graph_objects as go

from ..config import COLOR_XP1, COLOR_XP2, NAME_XP1, NAME_XP2
from .style import compute_inside_text


def plot_agreement_bars(category_labels, means_xp1, means_xp2, sems_xp1, sems_xp2, stars, title, y_range,
                        display_SEM=True, display_stars=True):
    """Grouped bars (experiment 1 vs. experiment 2) of the mean % of agreement for each category.

    means_* and sems_* are fractions (0-1), one per category; `stars` are the significance marks (one per category)
    drawn above the experiment 2 bars. Returns the figure.
    """

    data = [
        go.Bar(name=NAME_XP1,
               x=category_labels,
               y=[mean * 100 for mean in means_xp1],
               marker_color=COLOR_XP1,
               text=[compute_inside_text(mean) for mean in means_xp1],
               textposition='inside',
               textfont=dict(size=32, color='white'),
               error_y=dict(
                   type='data',
                   array=[sem * 100 for sem in sems_xp1],
                   visible=True,
                   color='black',
                   thickness=2,
                   width=5
               ) if display_SEM else None
               ),
        go.Bar(name=NAME_XP2,
               x=category_labels,
               y=[mean * 100 for mean in means_xp2],
               marker_color=COLOR_XP2,
               text=[compute_inside_text(mean) for mean in means_xp2],
               textposition='inside',
               textfont=dict(size=32, color='white'),
               error_y=dict(
                   type='data',
                   array=[sem * 100 for sem in sems_xp2],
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

    for i, (mean_xp2, star) in enumerate(zip(means_xp2, stars)):
        if star != '' and display_stars:
            # p-values: add the significance bracket of this category
            fig.add_shape(type="line", x0=i - 0.2, x1=i + 0.2, y0=mean_xp2 * 100 + bracket_y_offset, y1=mean_xp2 * 100 + bracket_y_offset,
                          line=dict(color="black", width=1.5))
        # (kept as in the original script: the text is added even when there is no star / stars are hidden)
        annotations.append(dict(x=i, y=mean_xp2 * 100 + bracket_y_offset + 1, text=star, showarrow=False, font=dict(size=stars_size)))

    # Update layout with annotations and styling
    fig.update_layout(
        barmode='group',
        bargap=0.1,
        title={
            'text': title,
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 40}
        },
        width=1600,
        height=900,
        plot_bgcolor='#fafafa',
        yaxis=dict(title=dict(text='% of agreement', font=dict(family='Arial', size=32)),
            tickfont=dict(size=32),
            range=y_range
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

    return fig


def plot_smoothed_agreement_vs_brightness(df_global_agreement, window_size=30):
    """Rolling mean (over `window_size` nuclei sorted by brightness) of the % of agreement of each experiment. Returns the figure."""

    # Sort values and calculate rolling average with a window size
    df_for_brightness_line_plot = df_global_agreement[['mean_brightness', '%_agreement_XP1', '%_agreement_XP2']].sort_values(by='mean_brightness')
    df_for_brightness_line_plot['XP1_smooth'] = df_for_brightness_line_plot['%_agreement_XP1'].rolling(window=window_size, min_periods=1).mean()
    df_for_brightness_line_plot['XP2_smooth'] = df_for_brightness_line_plot['%_agreement_XP2'].rolling(window=window_size, min_periods=1).mean()

    # Plot the smoothed line plot
    fig = go.Figure()

    fig.add_trace(go.Scatter(x=df_for_brightness_line_plot['mean_brightness'], y=df_for_brightness_line_plot['XP1_smooth'],
                             mode='lines', name='XP1 smoothed % agreement', line=dict(color=COLOR_XP1)))

    fig.add_trace(go.Scatter(x=df_for_brightness_line_plot['mean_brightness'], y=df_for_brightness_line_plot['XP2_smooth'],
                             mode='lines', name='XP2 smoothed % agreement', line=dict(color=COLOR_XP2)))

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
            font=dict(family='Arial', size=22),
            y=-0.14,
            x=0.22,
            orientation='h'
        ),
        width=1400,
        height=800,
    )

    return fig
