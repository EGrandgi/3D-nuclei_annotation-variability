# 3D-nuclei_annotation-variability

### TL;DR

We asked biologists from our lab to click on nuclei, and then checked whether they agreed or not.


### 🎯 Presentation and motivation
- This repository presents a two-phase **expert annotation experiment** conducted with cell biologists from the RESTORE laboratory (Toulouse, France).
- In biomedical image analysis, manual expert annotations are traditionally treated as the unquestioned "gold standard" for training deep learning models...
- ... yet human perception in 3D microscopy is inherently subjective!
- We conducted this experiment to **quantify inter-expert annotation variability** and evaluate how access to 3D context influences human consensus when identifying cell nuclei on images.


<p align="center">
  <img src="docs/images/pipeline-overview.png" alt="Overview: participants annotate nuclei in Fiji in two experiments (random slices without scrolling, or sequential slices with scrolling); the clicks are saved as CSV files, clustered by nucleus with HDBSCAN, and the agreement between annotators is analysed by experiment, brightness and position." width="100%">
</p>

### 🛠️ Experimental Setup & Protocol
* **Participants & dataset:** across two phases, 11 cell biologists annotated nuclei across **138 2D image slices sampled from 16 3D confocal microscopy stacks** of murine subcutaneous adipose tissue (SCAT).
* **Annotation method:** participants used **Fiji's multi-point tool** under standardised conditions to click on the center of each perceived nucleus, saving the (Z, Y, X) coordinates to CSV files.
* **Two experimental conditions:**
  * **Experiment 1 (2D-only):** slices were presented in **random order with no scrolling** permitted, forcing participants to evaluate nuclei in isolated planes.
  * **Experiment 2 (3D context):** slices were presented **sequentially with free 3D scrolling**, allowing annotators to inspect spatial continuity across adjacent slices.


### 📊 Key Findings & Results
* **3D point clustering:** to evaluate agreement at the individual nucleus level rather than on isolated 2D clicks, we applied **HDBSCAN 3D clustering** to group multi-slice clicks corresponding to the same 3D object.
* **Reduction in variability:** access to 3D scrolling in Experiment 2 significantly **reduced inter-expert disagreement** across all images (lowering the coefficient of variation in total annotation counts per image).

<p align="center">
  <img src="docs/images/cv-per-image.png" alt="Bar plot of the coefficient of variation (%) of the number of annotated nuclei for each image, for experiment 1 (orange) and experiment 2 (blue)." width="85%">
</p>

* **Impact of brightness & spatial position:**
  * **Bright nuclei** achieved high consensus (~95% agreement) under both conditions.
  * 3D context provided the largest boost in agreement for **dark/faint nuclei** (rising from **51.7% to 62.7%**) and **border slices** at the edges of image stacks (rising from **59.7% to 69.1%**).

<p align="center">
  <img src="docs/images/agreement-by-brightness.png" alt="Bar plot of the % of agreement between annotators for dark, intermediate and bright slices, in experiment 1 and experiment 2." width="48%">
  <img src="docs/images/agreement-by-position.png" alt="Bar plot of the % of agreement between annotators for middle and border slices, in experiment 1 and experiment 2." width="48%">
</p>

<sub>Mean % of agreement per nucleus slice, by slice brightness (left) and slice position (right). Error bars: SEM; *** : p ≤ 0.001 (Kruskal-Wallis test, experiment 1 vs. experiment 2).</sub>

* **Motivation for image simulation:** our experiment demonstrated that manual "ground truth" is inherently subjective. This finding directly motivated the creation of the procedural [NucGen3D simulator](https://github.com/mathieuserr/nucgen3D/tree/main) to generate consistent, unbiased annotated training images for **3D nuclei segmentation models**.


### ▶️ How to use

**Repository layout**

```
.
├── processing.py              # runs the whole analysis, step by step (`# %%` cells)
├── processing.ipynb           # original notebook version
├── nuclei_variability/        # the analysis code
│   ├── labels.py              #   raw Fiji files -> cleaned labels and nucleus counts
│   ├── clustering.py          #   3D HDBSCAN clustering of the clicks, outlier handling
│   ├── slice_features.py      #   mean brightness and position of each nucleus slice
│   ├── agreement.py           #   % of agreement between annotators for each nucleus
│   ├── stats.py               #   ANOVA / Kruskal-Wallis tests, SEM, text reports
│   ├── plotting/              #   all figures
│   ├── data_io.py, config.py  #   file helpers, colours and experiment names
├── protocol.md                # instructions given to the participants
├── docs/images/               # figures used in this README
├── requirements.txt
└── data/                      # not versioned (see below)
```

**Data to provide in `data/`**

```
data/
├── images/<ImageID>.tif
├── csv/images_metadata.csv                      # one row per image: image, nb_slices, first_slice, last_slice, original_size,
│                                                #   UL_corner_x/y, BR_corner_x/y, slice_order_XP1, keep_ind, keep_vs
└── labels/
    ├── experiment_1/raw_labels/<Participant>_<ImageID>.csv
    └── experiment_2/raw_labels/<Participant>_<ImageID>.csv
```

**Run**

```
pip install -r requirements.txt
python processing.py          # from the repository root
```

**What it produces** (written in `data/`)

| Step | Output |
|---|---|
| Cleaning and counting | `labels/experiment_*/usable_labels/`, `csv/participants.csv`, `csv/nucl_count_*.csv`, `plots/simple_nuclei_count/` (number of annotated nuclei per image and participant, mean and coefficient of variation per image) |
| Clustering | `labels/experiment_*/clustered_labels/` and `labels/both_experiments/clustered_labels/` (one nucleus = one cluster), `plots/2D_representation_clusters/`, `plots/3D_representation_clusters/` |
| Slice categories | `labels/both_experiments/clustered_labels/all_images_*.csv`: position (middle / border), brightness (dark / intermediate / bright) of each nucleus slice |
| Agreement | `csv/agreement_by_nucleus_HDBSCAN.csv`, `plots/agreement_by_category/` (bar plots, smoothed agreement vs. brightness, and `.txt` files with the ANOVA / Kruskal-Wallis tests and SEM) |

Figures are saved as `.png`, `.svg` and (interactive) `.html`.

**Clustering example**

<p align="center">
  <img src="docs/images/clusters-3d-example.png" alt="3D scatter plot (X, Y, slice) of the clicks of all participants on image 16 in experiment 1, coloured by cluster; the clicks of cluster 8 are shown in each slice above the plot." width="70%">
</p>

<sub>Image 16, experiment 1: clicks of all participants in 3D (X, Y, slice), coloured by HDBSCAN cluster. One cluster = one nucleus, `-1` = outlier clicks not assigned to any nucleus. Cluster 8 is shown slice by slice at the top.</sub>

The figures in `docs/images/` are annotated versions (arrows, zooms, layout) of the plots that `processing.py` writes to `data/plots/`.

### 💻 Environment
Python 3.13. Main packages: pandas, numpy, scipy, scikit-image, pillow, hdbscan, plotly and kaleido (static image export). The exact versions used are in `requirements.txt`.

### 📝 Citation
If you use this code or data, please consider citing:
 
**NucGen3D paper**

Grandgirard E., Dmitrašinović T., Barreau C., Sengenès C., Serrurier M., Sicre R. *NucGen3D: A synthetic framework for large-scale 3D nuclear segmentation with open-source training data and models.* Computers in Biology and Medicine, 215:111905, 2026. [doi:10.1016/j.compbiomed.2026.111905](https://doi.org/10.1016/j.compbiomed.2026.111905) · [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0010482526004695)

```bibtex
@article{GRANDGIRARD2026111905,
title = {NucGen3D: A synthetic framework for large-scale 3D nuclear segmentation with open-source training data and models},
journal = {Computers in Biology and Medicine},
volume = {215},
pages = {111905},
year = {2026},
issn = {0010-4825},
doi = {https://doi.org/10.1016/j.compbiomed.2026.111905},
url = {https://www.sciencedirect.com/science/article/pii/S0010482526004695},
author = {Emma Grandgirard and Théotime Dmitrašinović and Corinne Barreau and Coralie Sengenès and Mathieu Serrurier and Ronan Sicre}
}
```

**PhD manuscript**

Grandgirard E. *Simulation-based deep learning for 3D nuclei segmentation and cell type classification in label-free imaging.* PhD thesis, Artificial Intelligence [cs.AI], Université de Toulouse, 2025. NNT: 2025TLSES300. [HAL: tel-05649643](https://hal.science/tel-05649643v1)

```bibtex
@phdthesis{grandgirard2025thesis,
title = {Simulation-based deep learning for 3D nuclei segmentation and cell type classification in label-free imaging},
author = {Grandgirard, Emma},
school = {Universit{\'e} de Toulouse},
year = {2025},
note = {NNT: 2025TLSES300, HAL: tel-05649643},
url = {https://hal.science/tel-05649643v1}
}
```

### 🤝 Project Contributors
- Emma Grandgirard ✉️ egrandgi@gmail.com
- Théotime Dmitrašinović
- Corinne Barreau
- Coralie Sengenès
- Mathieu Serrurier

[RESTORE](https://restore-lab.fr/) | [ANITI](https://aniti.univ-toulouse.fr/fr_fr/) | [IRIT](https://www.irit.fr/) | [EUR CARe](https://care-graduateschool.fr/) | [Université de Toulouse](https://www.utoulouse.fr/)


We thank our colleagues from the RESTORE lab for their participation in the experiment! 🙏
