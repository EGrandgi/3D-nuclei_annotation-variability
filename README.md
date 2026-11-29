# Experts annotation experiment

This repository presents a two-phase **expert annotation experiment** conducted with experienced cell biologists from the RESTORE laboratory (Toulouse, France) to quantify **inter-annotator variability** and evaluate the impact of 3D contextual depth on manual nuclear segmentation.

### 🛠️ Experimental Setup & Protocol
* **Participants & Dataset:** Across two phases, 11 total cell biologists annotated nuclei across **138 2D image slices sampled from 16 3D confocal microscopy stacks** of murine subcutaneous adipose tissue (SCAT).
* **Annotation Method:** Participants used **Fiji's multi-point tool** under standardised conditions to click on the center of each perceived nucleus, saving the \\((Z, Y, X)\\) coordinates to CSV files.
* **Two Experimental Conditions:**
  * **Experiment 1 (2D-only):** Slices were presented in **random order with no scrolling** permitted, forcing participants to evaluate nuclei in isolated planes.
  * **Experiment 2 (3D context):** Slices were presented **sequentially with free 3D scrolling**, allowing annotators to inspect spatial continuity across adjacent slices.


### 📊 Key Findings & Results
* **3D Point Clustering:** To evaluate agreement at the individual nucleus level rather than on isolated 2D clicks, we applied **HDBSCAN 3D clustering** to group multi-slice clicks corresponding to the same 3D object.
* **Reduction in Variability:** Access to 3D scrolling in Experiment 2 significantly **reduced inter-expert disagreement** across almost all images (lowering the coefficient of variation in total annotation counts per image).
* **Impact of Brightness & Spatial Position:**
  * **Bright nuclei** achieved high consensus (~95% agreement) under both conditions.
  * 3D context provided the largest boost in agreement for **dark/faint nuclei** (rising from **51.7% to 62.7%**) and **border slices** at the edges of image stacks (rising from **59.7% to 69.1%**).
* **Motivation for Simulation:** Because human disagreement was never entirely eliminated even with 3D scrolling, the experiment demonstrated that manual "ground truth" is inherently subjective. This finding directly motivated the creation of the procedural **NucGen3D simulator** (REPOSITORY LINK) to generate perfectly consistent, unbiased training annotations.


### How to use
Show main tree with folders and files

Explain which notebooks / files to execute and what the output is 

SHOW FIGURES!

### Environment
Python 3.13 + main packages: xxxxxxxx

### Citation
Paper section + PhD manuscript chapter