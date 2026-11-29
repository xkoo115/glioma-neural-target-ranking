# Public datasets and processing code

Use the primary data provider to obtain each input. Each row links the publication, the particular data resource and the analysis implementation. Group plots are identified where numerical source tables were unavailable.

| Data source | Dataset | Primary publications | Local processing |
|---|---|---|---|
| Glioblastoma organoid circuit tracing · Sun et al. | [Provider](https://www.nature.com/articles/s41586-025-08634-7) | [10.1038/s41586-025-08634-7](https://doi.org/10.1038/s41586-025-08634-7) | [native_rank](analysis/native_rank.py) · [freeze](analysis/freeze.py) · [ordinal](analysis/ordinal.py) · [source_heatmap](analysis/source_heatmap.py) |
| Glial afferents at three graft sites · Hsieh et al. | [Provider](https://pmc-oa-opendata.s3.amazonaws.com/PMC11648874.1/pnas.2417420121.sapp.pdf) | [10.1073/pnas.2417420121](https://doi.org/10.1073/pnas.2417420121) | [native_rank](analysis/native_rank.py) · [diagnose](analysis/diagnose.py) · [evaluate](analysis/evaluate.py) · [ordinal](analysis/ordinal.py) |
| Allen Mouse Brain Connectivity Atlas · Oh et al. | [Provider](https://connectivity.brain-map.org/) | [10.1038/nature13186](https://doi.org/10.1038/nature13186) | [connectome](analysis/connectome.py) · [resolution](analysis/resolution.py) · [specialist](analysis/specialist.py) · [native_action_sign](analysis/native_action_sign.py) |
| Allen Mouse Common Coordinate Framework v3 · Wang et al. | [Provider](https://atlas.brain-map.org/) | [10.1016/j.cell.2020.04.007](https://doi.org/10.1016/j.cell.2020.04.007) | [connectome](analysis/connectome.py) · [resolution](analysis/resolution.py) · [display_inputs](analysis/display_inputs.py) |
| Remote cortical activation · Huang-Hobbs et al. | [Provider](https://www.nature.com/articles/s41586-023-06267-2) | [10.1038/s41586-023-06267-2](https://doi.org/10.1038/s41586-023-06267-2) | [issue_menus](analysis/issue_menus.py) · [outcomes](analysis/outcomes.py) |
| Cholinergic brainstem stimulation · Drexler et al. | [Provider](https://pmc-oa-opendata.s3.amazonaws.com/PMC12396346.1/NIHMS2096866-supplement-Source_Data.xlsx) | [10.1016/j.cell.2025.05.031](https://doi.org/10.1016/j.cell.2025.05.031) | [specialist](analysis/specialist.py) · [outcomes](analysis/outcomes.py) · [native_action_sign](analysis/native_action_sign.py) |
| Motor-cortex inhibition in QPP · Guo et al. | [Provider](https://doi.org/10.1158/1078-0432.25415472.v1) | [10.1158/1078-0432.CCR-23-0430](https://doi.org/10.1158/1078-0432.CCR-23-0430) | [chart_readings](analysis/chart_readings.py) · [outcomes](analysis/outcomes.py) |
| Serotonergic brainstem stimulation · Drexler et al. (preprint) | [Provider](https://pmc.ncbi.nlm.nih.gov/articles/PMC12715541/) | [10.64898/2025.12.10.693579](https://doi.org/10.64898/2025.12.10.693579) | [chart_readings](analysis/chart_readings.py) · [outcomes](analysis/outcomes.py) |
| Contralateral host inputs · Tetzlaff et al. | [Provider](https://ars.els-cdn.com/content/image/1-s2.0-S0092867424012765-mmc1.xlsx) | [10.1016/j.cell.2024.11.002](https://doi.org/10.1016/j.cell.2024.11.002) | [outcomes](analysis/outcomes.py) |
| Peritumoral seizures · Bouwen et al. | [Provider](https://www.nature.com/articles/s41467-025-66226-5) | [10.1038/s41467-025-66226-5](https://doi.org/10.1038/s41467-025-66226-5) | [outcomes](analysis/outcomes.py) |
| Glioma circuit remodelling · Nejo et al. | [Provider](https://www.nature.com/articles/s41467-025-60074-z) | [10.1038/s41467-025-60074-z](https://doi.org/10.1038/s41467-025-60074-z) | [outcomes](analysis/outcomes.py) |
| OpenNeuro ds007045 · Filimonova et al. | [Provider](https://doi.org/10.18112/openneuro.ds007045.v1.0.1) | [10.1038/s41597-026-07953-2](https://doi.org/10.1038/s41597-026-07953-2) | [human_mri](analysis/human_mri.py) · [display_inputs](analysis/display_inputs.py) |
| UPenn-GBM release 2, The Cancer Imaging Archive · Bakas et al. | [Provider](https://doi.org/10.7937/TCIA.709X-DN49) | [10.1038/s41597-022-01560-7](https://doi.org/10.1038/s41597-022-01560-7) | [human_mri](analysis/human_mri.py) · [template_registration](analysis/template_registration.py) · [display_inputs](analysis/display_inputs.py) |
| Human structural connectome · ENIGMA Toolbox | [Provider](https://github.com/MICA-MNI/ENIGMA/tree/b08974b55243060cbc1fad12c87048037446e8f7/enigmatoolbox/datasets/matrices/hcp_connectivity) | [10.1038/s41592-021-01186-4](https://doi.org/10.1038/s41592-021-01186-4) · [10.1016/j.neuroimage.2013.05.041](https://doi.org/10.1016/j.neuroimage.2013.05.041) | [human_mri](analysis/human_mri.py) |
| Desikan–Killiany parcellation · NiSpace volumetric distribution | [Provider](https://github.com/leondlotter/nispace-data/tree/18bb94553422084013b23b490ebdd302aff547bf/parcellation/DesikanKilliany) | [10.1016/j.neuroimage.2006.01.021](https://doi.org/10.1016/j.neuroimage.2006.01.021) | [human_mri](analysis/human_mri.py) · [wustl_4dfp](analysis/wustl_4dfp.py) · [display_inputs](analysis/display_inputs.py) |
| SRI24 adult brain template · Rohlfing et al. | [Provider](https://www.nitrc.org/projects/sri24/) | [10.1002/hbm.20906](https://doi.org/10.1002/hbm.20906) | [template_registration](analysis/template_registration.py) |
| MNI152NLin6Asym · TemplateFlow | [Provider](https://github.com/templateflow/tpl-MNI152NLin6Asym) | [10.1038/s41592-022-01681-2](https://doi.org/10.1038/s41592-022-01681-2) | [template_registration](analysis/template_registration.py) |
| Basal forebrain glioblastoma circuitry · Yang et al. | [Provider](https://ars.els-cdn.com/content/image/1-s2.0-S1535610825003307-mmc1.pdf) | [10.1016/j.ccell.2025.07.024](https://doi.org/10.1016/j.ccell.2025.07.024) | [yang_figure](analysis/yang_figure.py) · [chart_readings](analysis/chart_readings.py) |
| Clinical prehabilitation · Boccuni et al. | [Provider](https://pmc-oa-opendata.s3.amazonaws.com/PMC11447047.1/11060_2024_4774_MOESM1_ESM.pdf) | [10.1007/s11060-024-04774-4](https://doi.org/10.1007/s11060-024-04774-4) | [clinical_volumes](analysis/clinical_volumes.py) |
| Ghent Brain Tumor Connectomics · Aerts et al. | [Provider](https://doi.org/10.18112/openneuro.ds001226.v5.0.1) | [10.1038/s41597-022-01806-4](https://doi.org/10.1038/s41597-022-01806-4) · [10.1523/ENEURO.0083-18.2018](https://doi.org/10.1523/ENEURO.0083-18.2018) · [10.1016/j.neuroimage.2020.116738](https://doi.org/10.1016/j.neuroimage.2020.116738) | [functional](analysis/functional.py) · [rank_profile](analysis/rank_profile.py) · [functional_gain](analysis/functional_gain.py) |
| Washington University retrospective tumour fMRI · Leuthardt et al. | [Provider](https://doi.org/10.18112/openneuro.ds005003.v2.0.0) | [10.1016/j.nic.2017.06.011](https://doi.org/10.1016/j.nic.2017.06.011) · [10.1371/journal.pone.0236423](https://doi.org/10.1371/journal.pone.0236423) | [wustl_4dfp](analysis/wustl_4dfp.py) · [functional](analysis/functional.py) · [rank_profile](analysis/rank_profile.py) · [functional_gain](analysis/functional_gain.py) |
| Concurrent intracranial stimulation and fMRI · Thompson et al. | [Provider](https://doi.org/10.18112/openneuro.ds002799.v1.0.4) | [10.1038/s41597-020-00595-y](https://doi.org/10.1038/s41597-020-00595-y) | [surface_parcels](analysis/surface_parcels.py) · [functional](analysis/functional.py) · [functional_gain](analysis/functional_gain.py) |
| Olfactory sensory perturbation · Chen et al. | [Provider](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-04719-9/MediaObjects/41586_2022_4719_MOESM14_ESM.xlsx) | [10.1038/s41586-022-04719-9](https://doi.org/10.1038/s41586-022-04719-9) | [olfactory](analysis/olfactory.py) |
| Human organoid microenvironment perturbation · Ge et al. | [Provider](https://pmc-oa-opendata.s3.amazonaws.com/PMC12950190.1/NIHMS2142942-supplement-2.xlsx) | [10.1016/j.celrep.2025.116848](https://doi.org/10.1016/j.celrep.2025.116848) | [organoid](analysis/organoid.py) |
| GABAergic circuits in GL261 · Scalera et al. (preprint) | [Provider](https://doi.org/10.64898/2026.08.26.747200) | [10.64898/2026.08.26.747200](https://doi.org/10.64898/2026.08.26.747200) | [chart_readings](analysis/chart_readings.py) |

## Frozen shortlists and public group keys

Hsieh supplementary Table S1 supplies printed numerical readings. Yang Fig. 1D/G and S2–S4 and Tetzlaff Fig. 5H supply calibrated graphical measurements. The code reads the marks, records uncertainty and retains unscored source labels. The Tetzlaff provider is the Freiburg institutional copy of the published PDF, page 12. [Projection profiles](analysis/review_readouts.py) · [Frozen budgets](config/shortlist-review.json) · [Candidate rankings](analysis/review_budget.py) · [Paired summaries](analysis/review_summary.py) · [Supplementary figure](analysis/review_figure.py)

Obtain the three external chart files with `python run.py fetch shortlist`. [Yang Fig. 1, original high-resolution image](https://ars.els-cdn.com/content/image/1-s2.0-S1535610825003307-gr1_lrg.jpg) · [Yang supplementary PDF](https://ars.els-cdn.com/content/image/1-s2.0-S1535610825003307-mmc1.pdf) · [Tetzlaff published PDF, Freiburg](https://freidok.uni-freiburg.de/files/264096/6WUawADDsSB5WTc5/Characterizing+and+targeting+glioblastoma+neuron-tumor+networks.pdf)

The group-key audit inspects public PMC inventories, native intervention labels, and atlas coverage for the cortical DR/LC pair in a conference abstract. That abstract reports proliferation, with no keyed two-site whole-tumour burden or event table. [Cholinergic study](https://doi.org/10.1016/j.cell.2025.05.031) · [Serotonergic preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC12715541/) · [Park et al., conference abstract](https://doi.org/10.1093/neuonc/noag189.187) · [Key audit](analysis/site_keys.py)

## Files, panels and access

The public file manifest contains direct download URLs and checksums for the exact versions used. Large MRI releases and published plots can be placed locally using the descriptions below.

### Glioblastoma organoid circuit tracing · Sun et al.

Fig. 1–3; native Fig. 2g/i and ED5h counts. ED1 also uses the original Fig. 2e colour scale.

[Additional resource 1](https://www.nature.com/articles/s41586-025-08634-7/figures/2)

[Sun-MOESM12.xlsx](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-025-08634-7/MediaObjects/41586_2025_8634_MOESM12_ESM.xlsx)

[Sun-MOESM19.xlsx](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-025-08634-7/MediaObjects/41586_2025_8634_MOESM19_ESM.xlsx)

[sun-fig2.png](https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fs41586-025-08634-7/MediaObjects/41586_2025_8634_Fig2_HTML.png)

### Glial afferents at three graft sites · Hsieh et al.

Figs. 2–3; printed SI Table S1, pages 5–7.

[hsieh-si.pdf](https://pmc-oa-opendata.s3.amazonaws.com/PMC11648874.1/pnas.2417420121.sapp.pdf)

### Allen Mouse Brain Connectivity Atlas · Oh et al.

Figs. 1–3,5, ED3; bilateral projection matrices and separate PPN/LDT injection experiments.

[Additional resource 1](https://connectivity.brain-map.org/projection/experiment/264566672) · [Additional resource 2](https://connectivity.brain-map.org/projection/experiment/267151656)

[Oh-41586_2014_BFnature13186_MOESM71_ESM.xlsx](https://static-content.springer.com/esm/art%3A10.1038%2Fnature13186/MediaObjects/41586_2014_BFnature13186_MOESM71_ESM.xlsx)

[Oh-41586_2014_BFnature13186_MOESM70_ESM.xlsx](https://static-content.springer.com/esm/art%3A10.1038%2Fnature13186/MediaObjects/41586_2014_BFnature13186_MOESM70_ESM.xlsx)

[unilateral-264566672.json](https://api.brain-map.org/api/v2/data/query.json?criteria=model%3A%3AProjectionStructureUnionize%2Crma%3A%3Acriteria%2C%5Bsection_data_set_id%24eq264566672%5D%5Bis_injection%24eqfalse%5D%5Bhemisphere_id%24in1%2C2%5D&num_rows=all)

[unilateral-267151656.json](https://api.brain-map.org/api/v2/data/query.json?criteria=model%3A%3AProjectionStructureUnionize%2Crma%3A%3Acriteria%2C%5Bsection_data_set_id%24eq267151656%5D%5Bis_injection%24eqfalse%5D%5Bhemisphere_id%24in1%2C2%5D&num_rows=all)

### Allen Mouse Common Coordinate Framework v3 · Wang et al.

Figs. 1–3; 100-µm annotations and regional ontology used to locate the lesion and render the mesh.

[annotation-100.nrrd](https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/annotation_100.nrrd)

[ontology.json](https://api.brain-map.org/api/v2/structure_graph_download/1.json)

### Remote cortical activation · Huang-Hobbs et al.

Figs. 1,4 and ED9; original infiltration counts (Fig. 1E) and separate RCAS survival events (ED1A).

[Huang-Fig1.xlsx](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-023-06267-2/MediaObjects/41586_2023_6267_MOESM10_ESM.xlsx)

[Huang-Source_Data_Extended_Data_Fig._1.xlsx](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-023-06267-2/MediaObjects/41586_2023_6267_MOESM14_ESM.xlsx)

### Cholinergic brainstem stimulation · Drexler et al.

Figs. 1,5 and ED3,8; Fig. 2, murine training and the pontine/thalamic PDX active and mock arms.

[drexler-source-data.xlsx](https://pmc-oa-opendata.s3.amazonaws.com/PMC12396346.1/NIHMS2096866-supplement-Source_Data.xlsx)

### Motor-cortex inhibition in QPP · Guo et al.

Fig. 5c; S6D and S6G are measured from the published figure; separate BLI and survival groups.

[guo-s6.pdf](https://ndownloader.figshare.com/files/45061899)

### Serotonergic brainstem stimulation · Drexler et al. (preprint)

Fig. 5d, ED8; Fig. 1O legend-only curve reading. The caption assigns different group identities.

[Additional resource 1](https://doi.org/10.64898/2025.12.10.693579)

### Contralateral host inputs · Tetzlaff et al.

ED10a; workbook sheet Portion_contralateral_Fig5.

[tetz-original.xlsx](https://ars.els-cdn.com/content/image/1-s2.0-S0092867424012765-mmc1.xlsx)

### Peritumoral seizures · Bouwen et al.

ED10b; Fig. 4d native cross-sectional tumour area (mm²).

[41467_2025_66226_MOESM7_ESM.xlsx](https://pmc-oa-opendata.s3.amazonaws.com/PMC12673072.1/41467_2025_66226_MOESM7_ESM.xlsx)

### Glioma circuit remodelling · Nejo et al.

ED10c; Fig. 5c, individual survival times and event status under perampanel or control.

[41467_2025_60074_MOESM10_ESM.xlsx](https://pmc-oa-opendata.s3.amazonaws.com/PMC12098748.1/41467_2025_60074_MOESM10_ESM.xlsx)

### OpenNeuro ds007045 · Filimonova et al.

Fig. 6; standardized pretreatment MNI lesion masks; the paper used the public dataset derivatives.

Place the original *_MNI152_tumor-mask.nii.gz files below openneuro-masks/. The hosted DOI is a versioned data citation; source-object identities were checked in the original analysis.

[Additional resource 1](https://openneuro.org/datasets/ds007045) · [Additional resource 2](https://github.com/OpenNeuroDatasets/ds007045)

### UPenn-GBM release 2, The Cancer Imaging Archive · Bakas et al.

Fig. 6; presurgical SRI-aligned reviewed or automated labels, one preferred mask per individual.

Place original UPENN-GBM-*_11_*segm.nii.gz files under upenn-masks/ or upenn-official/. Reviewed masks have priority. Cite the TCIA data DOI and the cohort paper.

[Additional resource 1](https://www.cancerimagingarchive.net/collection/upenn-gbm/) · [Additional resource 2](https://huggingface.co/datasets/MedOtter/UPENN-GBM/tree/662f85bd477f2f6306c0702d2e44301b716ae45c)

### Human structural connectome · ENIGMA Toolbox

Fig. 6; 82-area structural matrix and its ordered labels.

[strucMatrix_with_sctx.csv](https://raw.githubusercontent.com/MICA-MNI/ENIGMA/b08974b55243060cbc1fad12c87048037446e8f7/enigmatoolbox/datasets/matrices/hcp_connectivity/strucMatrix_with_sctx.csv)

[strucLabels_with_sctx.csv](https://raw.githubusercontent.com/MICA-MNI/ENIGMA/b08974b55243060cbc1fad12c87048037446e8f7/enigmatoolbox/datasets/matrices/hcp_connectivity/strucLabels_with_sctx.csv)

### Desikan–Killiany parcellation · NiSpace volumetric distribution

Fig. 6 and ED5; DK regional labels in MNI152NLin6Asym, 68 cortical areas.

[Additional resource 1](https://doi.org/10.12751/g-node.2mnxpm)

[dk68.nii.gz](https://raw.githubusercontent.com/leondlotter/nispace-data/18bb94553422084013b23b490ebdd302aff547bf/parcellation/DesikanKilliany/MNI152NLin6Asym/parc-DesikanKilliany_space-MNI152NLin6Asym.label.nii.gz)

[dk68-label.txt](https://raw.githubusercontent.com/leondlotter/nispace-data/18bb94553422084013b23b490ebdd302aff547bf/parcellation/DesikanKilliany/MNI152NLin6Asym/parc-DesikanKilliany_space-MNI152NLin6Asym.label.txt)

### SRI24 adult brain template · Rohlfing et al.

Fig. 6; SRI SPGR template for UPenn registration.

[spgr.nii](https://www.nitrc.org/frs/download.php/4499/sri24_anatomy_nifti.zip)

### MNI152NLin6Asym · TemplateFlow

Fig. 6; nonlinear asymmetric reference T1w and brain mask at 2 mm.

[MNI-T1.nii.gz](https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_res-02_T1w.nii.gz)

[MNI-brain.nii.gz](https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz)

### Basal forebrain glioblastoma circuitry · Yang et al.

ED1,2; supplementary figures S9/S10, grouped BLI and survival from the original vector plots.

Save the publisher's supplementary PDF containing S9 and S10 as yang-supp.pdf. The reader uses original plot paths and axes.

[yang-supp.pdf](https://ars.els-cdn.com/content/image/1-s2.0-S1535610825003307-mmc1.pdf)

### Clinical prehabilitation · Boccuni et al.

ED4; native printed before/after volumes and Table 1 treatment intervals.

[boccuni-si.pdf](https://pmc-oa-opendata.s3.amazonaws.com/PMC11447047.1/11060_2024_4774_MOESM1_ESM.pdf)

[boccuni.xml](https://pmc-oa-opendata.s3.amazonaws.com/PMC11447047.1/PMC11447047.1.xml)

### Ghent Brain Tumor Connectomics · Aerts et al.

ED5; presurgical TVB native DK68 functional time series.

Use the presurgical release and its FC.mat time series. The same authors also provide a postoperative dataset.

[Additional resource 1](https://openneuro.org/datasets/ds001226/versions/5.0.1)

### Washington University retrospective tumour fMRI · Leuthardt et al.

ED5; original 4dfp residual time series and intact voxel grid.

The release requests both publications. Download fda_language.tar.gz and the 711-space transforms linked below.

[Additional resource 1](https://openneuro.org/datasets/ds005003/versions/2.0.0) · [Additional resource 2](https://github.com/OpenNeuroDatasets/ds005003/blob/2.0.0/dataset_description.json)

[mni-to-711-fsl.mat](https://raw.githubusercontent.com/DosenbachGreene/processing_pipeline/8be76287c68caf556ed96ba42d116c02a9b77c66/tools/FSLTransforms/MNI152_T1_to_711-2B_333.mat)

[mni-to-711-1mm.mat](https://raw.githubusercontent.com/DosenbachGreene/processing_pipeline/8be76287c68caf556ed96ba42d116c02a9b77c66/tools/FSLTransforms/MNI152_T1_to_711-2B_111.mat)

[711-1to3-fsl.mat](https://raw.githubusercontent.com/DosenbachGreene/processing_pipeline/8be76287c68caf556ed96ba42d116c02a9b77c66/tools/FSLTransforms/711-2B_111_to_711-2B_333.mat)

### Concurrent intracranial stimulation and fMRI · Thompson et al.

ED5; BIDS timing, motion covariates and observed receiver responses to experimental stimulation.

[Additional resource 1](https://openneuro.org/datasets/ds002799/versions/1.0.4)

[fsavg5-L-dk.label.gii](https://templateflow.s3.amazonaws.com/tpl-fsaverage/tpl-fsaverage_hemi-L_den-10k_atlas-Desikan2006_seg-aparc_dseg.label.gii)

[fsavg5-R-dk.label.gii](https://templateflow.s3.amazonaws.com/tpl-fsaverage/tpl-fsaverage_hemi-R_den-10k_atlas-Desikan2006_seg-aparc_dseg.label.gii)

### Olfactory sensory perturbation · Chen et al.

ED6; paired left/right olfactory bulb volumes in the Fig. 2 workbook.

[chen-fig2.xlsx](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-04719-9/MediaObjects/41586_2022_4719_MOESM14_ESM.xlsx)

### Human organoid microenvironment perturbation · Ge et al.

ED7; native Tables S1, S4 and S5, preserving human donor identity.

[ge-tables.xlsx](https://pmc-oa-opendata.s3.amazonaws.com/PMC12950190.1/NIHMS2142942-supplement-2.xlsx)

### GABAergic circuits in GL261 · Scalera et al. (preprint)

ED8; Fig. 1I/J and 2F/G, group MRI data read from published plots.
