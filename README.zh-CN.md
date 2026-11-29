<p align="center"><a href="README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong></p>

<h1 align="center">胶质瘤神经干预靶点排序</h1>

<p align="center">如果两个神经位点都与胶质瘤相连，能否仅凭治疗前的病灶位置，判断应该刺激或抑制哪一个？</p>

<p align="center"><a href="#快速复现">快速复现</a> &nbsp;·&nbsp; <a href="#方法流程">方法流程</a> &nbsp;·&nbsp; <a href="#实验结果">实验结果</a> &nbsp;·&nbsp; <a href="DATASETS.md">数据与引用</a></p>

[![论文框架图。在 Allen 小鼠图谱中定位丘脑移植病灶，按干预前资料为候选神经来源排序，再用示踪、实际刺激和肿瘤结局分别检验。](docs/figures/framework-zh.png)](docs/figures/framework-zh.png)

*论文 **Neural target ranking and tumour response across glioma locations** 的图 1。底部从左到右是投射到移植灶的神经元计数、激活核团后的肿瘤细胞增殖，以及激活皮层后的生存曲线。三项读数来自不同实验，分别检验来源定位、靶点干预和控瘤结局。* [绘图代码](analysis/target_plates.py) · [数据来源](DATASETS.md)

## 快速复现

使用 Python 3.12。下面的命令从作者公开的原始数表重跑小鼠核心实验，生成正文图 1–4 和扩展图 10。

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

下载文件保存在 `work/inputs/`。框架图在 `work/results/figures/Fig1.pdf`，模型与解剖规则逐靶点的疗效核对表在 `work/results/challenge/therapy-verdict.csv`。已有本地数据时，可在子命令前指定 `--data /path/to/inputs --work /path/to/results`。在 Windows 的 PowerShell 中，可用 `py -3.12 -m venv .venv` 创建环境，再用 `.venv\Scripts\Activate.ps1` 激活。

## 方法流程

| 阶段 | 输入 | 可以核对的结果 |
|---|---|---|
| **拟合** | 治疗前移植位置、参考连接，以及示踪实验测得的各来源神经元计数 | 留出一个病灶位置时的来源排名，以及同时留出两个位置时能否恢复真实换序。[排序模型](analysis/ordinal.py) |
| **提名** | 拟合后的模型、预先固定的候选位点，以及激活或抑制方式 | 各方法在相同解剖输入和相同名额下给出的候选列表。程序先保存列表及其校验值，再与疗效表关联。[候选菜单](config/site-menus.json) · [提名代码](analysis/issue_menus.py) |
| **核对结局** | 已保存的提名和独立研究中真正施加过的干预 | 哪个靶点实测过、测的是哪个终点，以及该比较能否判断两种选择谁更好。[结局分析](analysis/outcomes.py) |

`python run.py reproduce` 按顺序运行这三个阶段。逐步复核时，在同一输出目录依次运行 `python run.py fit`、`python run.py nominate` 和 `python run.py outcomes`。

## 实验结果

| 问题 | 实测结果 |
|---|---|
| **能否找到最强的神经输入来源？** | 在纹状体、运动皮层和丘脑三个植入位置，改进模型分别把实测第一来源排在**第 3、1、5 名**，使用相同坐标的最近位点规则排在**第 1、2、8 名**。三个位置来自同一株参与方法开发的细胞系，评估时逐位置留出。[Hsieh 等](https://doi.org/10.1073/pnas.2417420121) |
| **能否判断两个来源何时换序？** | 同时留出被比较的两份 Hsieh 细区谱后，模型恢复了 **8/17** 个严格换序。最近规则也恢复了这 8 个，另外还恢复了 3 个，共 **11/17**。训练仍保留全部 Sun 粗区数据，包括运动皮层植入位置。[逐对评估](analysis/portability_audit.py) |
| **真实疗效支持哪个位点？** | 在必须选择一侧皮层激活的实验中，模型选对侧，最近规则选病灶同侧。两种程序都在出生后第 30 天检查病灶对侧皮层。相对于各自溶媒，对侧激活组的肿瘤阳性切片比例增幅多了 **40.11 个百分点**。另一项生存实验只比较了对侧激活和溶媒，两种位点对生存的差异仍待检验。[Huang-Hobbs 等](https://doi.org/10.1038/s41586-023-06267-2) |

## 同等名额下的复核

主分析固定每种方法提名三个候选。首选不同，或前三名重合不足两个时触发复核。触发的来源谱展示三个名额，其余展示一个。联合名单保留两种方法的首选。[冻结规则](config/shortlist-review.json) · [配对计算](analysis/review_budget.py)

~~~sh
python run.py fetch shortlist
python run.py shortlist issue
python run.py shortlist evaluate
python run.py figures S1
python run.py key-audit
~~~

先执行 `fit`。两条 shortlist 命令分别生成基线名单和核对实测来源。输出目录 `work/results/review-budget/` 中，`decisions.csv` 记录首选、重合数和转人工标记，`adjudication.csv` 列出每个来源谱的命中和不确定性，`paired-summary.csv` 汇总同预算下的比较。分组核查命令读取公开档案清单及工作簿的治疗臂标签。

固定三个名额，两种方法都命中 LN229 的纹状体和运动皮层，均漏掉丘脑。按复核规则共展示七个候选，丘脑仍漏选。三个外部前额叶供体的同侧首位来源两者都命中。排除病灶本区后，另一组纹状体移植的皮层来源只有 AI 命中，三个前额叶供体的对侧运动来源只有最近规则命中。这些结果测量的是神经输入。[Yang 等](https://doi.org/10.1016/j.ccell.2025.07.024) · [Tetzlaff 等](https://doi.org/10.1016/j.cell.2024.11.002)

## 按实验复现

| 实验 | 输入与入口 |
|---|---|
| **两处脑干核团的实际干预** | 同一供体的移植材料分别植入桥脑和丘脑。PPN/LDT 专用示踪模型和按病灶位置查表，都找到了激活后增殖较低的核团。终点是 24 小时 EdU。两位置等权时，模型和查表所选组的增殖均值均为 16.27%，固定激活 PPN 为 24.58%，固定激活 LDT 为 24.31%，假刺激为 15.58%。与原图图注相比，原始工作簿的桥脑假刺激组和丘脑 LDT 组各少一个数值。[专用模型](analysis/specialist.py) · [Drexler 等](https://doi.org/10.1016/j.cell.2025.05.031) |
| **人体 MRI · 正文图 6** | 按数据目录获取 OpenNeuro 和 UPenn 的术前分割掩模。完成示踪拟合后，依次执行 `python run.py fetch templates`、`python run.py human`、`python run.py figures 6`。单独训练的人体迁移模型评估了 **137 位患者**的解剖提名及稳定性。这些患者缺少与提名靶点相配的抗肿瘤刺激结局。[MRI 处理](analysis/human_mri.py) · [数据目录](DATASETS.md) |
| **从原文图读数 · 正文图 5** | 图 5c、d 使用 QPP 和中缝核研究的已发表图。QPP 同侧抑制的第 21 天 BLI 均值为溶媒组的 0.489 倍。另一批动物的图读中位生存约为 37 天和 28 天。模型和最近规则选中了同一位置，对侧抑制未测。按下方的校准和分组说明在本地取点，再运行 `outcomes` 和 `figures 5`。中缝核原图的图例与图注给出了不同的分组定义。[本地取点工具](analysis/chart_readings.py) |
| **功能影像与辅助实验** | `python run.py fetch functional` 获取功能影像使用的模板和变换。`python run.py fetch supplement` 和 `python run.py secondary` 依次获取和处理预康复体积配对、双侧嗅球体积和类器官供体结局。[功能数据处理](analysis/functional.py) · [患者层面比较](analysis/functional_gain.py) · [各数据集对应脚本](DATASETS.md) |

<details>
<summary><strong>图读数格式和其他命令</strong></summary>

将数字化结果保存为 `work/inputs/chart-readings.csv`，列名为 `panel, series, kind, x, y`。`QPP-S6D` 使用 `kind=points`，分组为 `control` 和 `inhibit`，BLI 纵轴单位为百万。`QPP-S6G` 和 `raphe-1O` 使用 `kind=survival`，横轴为天，纵轴为 0–1 生存概率，记录起点及每段平台的起点。QPP 使用 `control/inhibit`，中缝核按图例使用 `DR/MR/mock`。

`sources` 子命令可列出数据地址。安装中文字体后，`python run.py figures zh` 可绘制中文框架图。历史干预方向敏感性分析见 [native_action_sign.py](analysis/native_action_sign.py)。[机器可读的清单](config/public-sources.json) 提供 36 个可下载文件的原始地址和校验值。

</details>

公开绘图命令覆盖正文图 1–6 和扩展图 9、10。扩展图 1–8 的输入和相应脚本见数据目录。扩展图 1、3、8 的历史读图监督分析和扩展图 5 的留出配对构造还用到核心流程以外的处理步骤。

PDX 两个实测位点的差值、精确检验和图注人数核对结果保存在 `work/results/specialist/`。录入 S6D 的本地图读数后，QPP 比值、条件重抽样区间与精确秩检验保存在 `work/results/challenge/qpp-figure-check/qpp-day21-summary.csv`。

## 数据与引用

[数据与代码目录](DATASETS.md) 将 **25 项公开资源**逐一对应到原始论文、数据入口和处理脚本。复用实验时，请引用相应的原始数据集和论文。`paper-v1.2.1` 标签标识本文使用的公开代码版本。
