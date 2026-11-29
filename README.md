<p align="center"><strong>English</strong> &nbsp;·&nbsp; <a href="README.zh-CN.md">简体中文</a></p>

<h1 align="center">Neural target ranking in glioma</h1>

<p align="center">If two neural sites connect to a glioma, can its location before treatment tell us which site to stimulate or suppress?</p>

<p align="center"><a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#how-it-works">How it works</a> &nbsp;·&nbsp; <a href="#what-the-experiments-show">Results</a> &nbsp;·&nbsp; <a href="DATASETS.md">Data &amp; citations</a></p>

[![Paper framework. A thalamic graft is localized in the Allen mouse atlas. Candidate neural inputs are ranked before separate tests against tracing, stimulation and tumour outcomes.](docs/figures/framework-en.png)](docs/figures/framework-en.png)

*Figure 1 from **Neural target ranking and tumour response across glioma locations**. The lower panels show counts of neurons projecting to a graft, tumour-cell proliferation after activating a nucleus, and survival after cortical activation. Each comes from a separate experiment.* [Figure code](analysis/target_plates.py) · [Sources](DATASETS.md)

## Quick start

Use Python 3.12. The commands below reproduce the core mouse analyses from the original numerical tables and draw Figures 1–4 and Extended Data Figure 10.

~~~sh
git clone --depth 1 --branch paper-v1.2.1 https://github.com/xkoo115/glioma-neural-target-ranking.git
cd glioma-neural-target-ranking
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python run.py fetch core
python run.py fetch outcome
python run.py reproduce
python run.py figures 1 2 3 4 ED10
~~~

Downloads go into `work/inputs/`. Open `work/results/figures/Fig1.pdf` for the framework or `work/results/challenge/therapy-verdict.csv` for the site-by-site outcome comparison. To use data already on disk, put `--data /path/to/inputs --work /path/to/results` before the command name. On Windows, use `py -3.12 -m venv .venv` to create the environment and `.venv\Scripts\Activate.ps1` to activate it in PowerShell.

## How it works

| Stage | What goes in | What you can inspect |
|---|---|---|
| **Fit** | Pretreatment graft location, reference connections and published counts of neurons projecting to each graft | Ranks for a held-out location and changes in source order when both tested locations are withheld. [Ordinal model](analysis/ordinal.py) |
| **Nominate** | The fitted model, a fixed set of candidate sites and an action such as activation or suppression | One ordered list per method, with the same anatomical inputs and nomination budget. The code records a fingerprint of the calls before the outcome join. [Candidate menus](config/site-menus.json) · [Nomination code](analysis/issue_menus.py) |
| **Join outcomes** | The saved calls and independent experiments that actually perturbed a candidate site | Which interventions were observed, which endpoints were measured, and whether the comparison distinguishes the two choices. [Outcome analysis](analysis/outcomes.py) |

`python run.py reproduce` runs these three stages in order. For a stepwise replay, run `python run.py fit`, `python run.py nominate` and `python run.py outcomes` with the same working directory.

## Equal-budget review

The primary comparison gives each method three candidates. Refer a profile when the first choices differ or fewer than two of the first three overlap. Unflagged profiles use one slot and flagged profiles use three. The combined packet retains both first choices. [Locked rules](config/shortlist-review.json) · [Paired evaluation](analysis/review_budget.py)

~~~sh
python run.py fetch shortlist
python run.py shortlist issue
python run.py shortlist evaluate
python run.py figures S1
python run.py key-audit
~~~

Run `fit` first. The two shortlist commands write the baseline calls and then join the original tracing measurements. In `work/results/review-budget/`, `decisions.csv` lists referrals, `adjudication.csv` gives every profile and `paired-summary.csv` gives candidate costs and coverage. The key audit reads public archive inventories and native intervention labels.

At three slots both methods covered the same two of three LN229 placements. Referring the striatal and motor placements used seven slots in total and both missed the thalamic leader. Both recovered the leading ipsilateral source in three external prefrontal donors. With the overlap with the graft removed, only the model recovered the cortical source in a separate striatal graft group, while only proximity recovered the contralateral motor source in all three prefrontal donors. These are measurements of anatomical input. [Yang et al.](https://doi.org/10.1016/j.ccell.2025.07.024) · [Tetzlaff et al.](https://doi.org/10.1016/j.cell.2024.11.002)

## What the experiments show

| Experiment | Observed result |
|---|---|
| **Can the model find the leading input?** | Across striatal, motor-cortex and thalamic placements, the amended model ranked the measured leader **3rd, 1st and 5th**. The same-coordinate nearest rule ranked it **1st, 2nd and 8th**. These are held placements from one cell line used during method development. [Hsieh et al.](https://doi.org/10.1073/pnas.2417420121) |
| **Does it know when two sources switch order?** | The model recovered **8/17** stringent reversals. Nearest recovered those eight and three more (**11/17**). Each comparison withholds both tested Hsieh fine profiles. All Sun coarse-label data, including motor-cortex grafts, remain in training. [Paired analysis](analysis/portability_audit.py) |
| **Which site has the better measured outcome?** | Given a choice of activating either cortical hemisphere, the model chose the opposite side and nearest chose the lesion side. At postnatal day 30, the increase relative to the matched vehicle in the percentage of sampled sections with tumour cells in contralateral cortex was **40.11 percentage points greater** under opposite-side activation. In a separate survival experiment only the opposite side and vehicle were measured, leaving the two-site survival comparison open. [Huang-Hobbs et al.](https://doi.org/10.1038/s41586-023-06267-2) |

## Reproduce a specific experiment

| Analysis | Inputs and entry point |
|---|---|
| **Two brainstem targets** | The PPN/LDT tracer model and the location lookup both identified the lower-proliferation activation site in pontine and thalamic grafts from one donor. The original workbook measures EdU at 24 hours. The nominated and lookup sites averaged 16.27% EdU across placements, versus 24.58% for always activating PPN, 24.31% for always activating LDT and 15.58% for mock. The workbook has one fewer pontine mock and one fewer thalamic LDT observation than the published captions. [Specialist model](analysis/specialist.py) · [Drexler et al.](https://doi.org/10.1016/j.cell.2025.05.031) |
| **Human MRI · Figure 6** | Obtain the OpenNeuro and UPenn preoperative masks as described in the catalogue. After the tracing fit, run `python run.py fetch templates`, `python run.py human` and `python run.py figures 6`. The separate human model measures nomination stability in **137 patients**. These cases have no linked antitumour stimulation outcomes. [MRI processing](analysis/human_mri.py) · [Data catalogue](DATASETS.md) |
| **Plot-derived outcomes · Figure 5** | Panels 5c,d require local readings of the published QPP and raphe figures. At the tested QPP site, treated day-21 BLI was 0.489 times the vehicle mean, with estimated survival medians of about 37 versus 28 days in a separate cohort. The model and nearest rule both nominated that site. The other side was untested. Use the calibration and series names below, then rerun `outcomes` and `figures 5`. The raphe plot legend and caption specify different groups. [Local digitizer](analysis/chart_readings.py) |
| **Functional and ancillary analyses** | `python run.py fetch functional` retrieves the templates and transforms for functional processing. `python run.py fetch supplement` followed by `python run.py secondary` processes clinical volume pairs, olfactory bulb volumes and donor organoid outcomes. [Functional processing](analysis/functional.py) · [Patient-level comparisons](analysis/functional_gain.py) · [All study-specific scripts](DATASETS.md) |

<details>
<summary><strong>Plot-reading format and additional commands</strong></summary>

Save local readings as `work/inputs/chart-readings.csv` with columns `panel, series, kind, x, y`. For `QPP-S6D`, record BLI points (`kind=points`) in millions using series `control` and `inhibit`. For `QPP-S6G` and `raphe-1O`, record time in days and survival probability on a 0–1 scale (`kind=survival`), including the initial point and the start of each plateau. QPP uses `control/inhibit`. Raphe uses the plotted `DR/MR/mock` labels.

The `sources` command lists dataset links. `python run.py figures zh` draws the Chinese framework with an installed CJK font. The historical action-sign sensitivity is available in [native_action_sign.py](analysis/native_action_sign.py). The [manifest](config/public-sources.json) supplies original provider URLs and checksums for 36 downloadable files across the analyses.

</details>

Figures 1–6 and Extended Data Figures 9 and 10 can be drawn with the public figure command. Extended Data Figures 1–8 have study-specific inputs and scripts in the catalogue. The historical heatmap-supervised analyses in ED1, ED3 and ED8 and the held-pair construction behind ED5 have additional processing steps outside the core runner.

The native PDX contrasts, exact tests and workbook-versus-caption count checks are saved under `work/results/specialist/`. With local S6D readings, the QPP ratio, conditional bootstrap interval and exact rank test are saved in `work/results/challenge/qpp-figure-check/qpp-day21-summary.csv`.

## Data and citation

The [catalogue](DATASETS.md) pairs each of the **25 public resources** with its original publication, dataset address and processing script. Cite the originating datasets and papers for the analyses you reuse. The `paper-v1.2.1` tag identifies the code snapshot for the manuscript.
