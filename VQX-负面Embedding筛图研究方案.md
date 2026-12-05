# VQX 研究：复用生成用负面 embedding 筛图

## 结论与研究边界

**可以研究。** 生成用 textual inversion（TI）本身是文本编码器的可学习输入，需再接图像编码器或条件扩散模型，才能计算针对已有图像的数值。这样的数值能否区分坏图，需要在有独立人工标签的图集上测。公开研究支持“把文本反演和扩散模型改用于分类”的路线，尚未找到 `EasyNegative`、`badhandv4` 直接作为 AI 图片缺陷检测器的公开、可复现准确率。

此前[Embedding 本机核查](./VQX-Embedding定位与本机证据.md)中“不是检测器”的意思是**原权重没有接收图像并给出坏图概率的原生接口**。此次把改造后用于筛图作为独立研究方向。

## 已验证的研究依据

1. **TI 接入 CLIP 后做图文对照。** WACV 2025《Multi-Class Textual-Inversion Secretly Yields a Semantic-Agnostic Classifier》研究了用生成 TI 与 CLIP 特征做分类，进一步训练 MC-TI 改善分类。在每类 16 张训练图的 12 个数据集平均上，作者报告普通 TI 40.0%、加入判别训练的 MC-TI 82.0%。其少样本和类间训练条件与下载现成负面向量的零样本用法不同，论文分类结果不能直接迁移到坏手评估。[论文与表 1](https://arxiv.org/html/2410.22317v1#S4.T1)
2. **条件扩散模型比较图像与提示。** ICCV 2023 的 Diffusion Classifier 使用同一图像加噪，比较不同文本条件下去噪误差，用于零样本分类。论文没有证明任意 Civitai 负面 TI 可以识别 AI 生成缺陷；作者实现默认评估普通文本，需要加 TI 加载与相应编码器适配。[论文与公式](https://diffusion-classifier.github.io/) · [作者代码](https://github.com/diffusion-classifier/diffusion-classifier)
3. **学习正常／异常的向量。** AnomalyCLIP 为 CLIP 专门学习正常与异常提示，覆盖工业和医学异常场景。可借鉴训练与定位思路，在 AI 图像的人体手部、脸部、局部结构上另建数据和对照；其公开 benchmark 不能证明生成图适用。[论文](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d7b50b8ac2c781a12f26155f48310d8d-Abstract-Conference.html) · [代码](https://github.com/zqhang/AnomalyCLIP)

## 本机 CPU 冒烟：EasyNegative 进入图文空间

2026-12-05 使用本机 OpenCLIP ViT-L/14 OpenAI 双塔、OpenCLIP 3.3.0、CPU 两线程，加载本机 `EasyNegative.safetensors` 的 8×768 学习向量。将其插入 `an anime illustration` 文本的结束符之前，经过文本 Transformer、结束符池化和 text projection，再与图像编码后的归一化特征计算余弦。视觉输入为本机 640×800 Anima 样图及其高斯模糊半径 6 的合成版本，预处理采用 OpenCLIP 所配模型处理器。两张图只用于接口冒烟。

| 测试输入 | 含 EasyNegative 的文本 | 不含 embedding 的上下文 | 普通 `deformed hands` 描述 | 普通 `well drawn hands` 描述 |
|---|---:|---:|---:|---:|
| 原图 | 0.2194 | 0.2043 | 0.1924 | 0.1965 |
| 人工模糊版 | 0.1927 | 0.1753 | 0.1801 | 0.1661 |

该实现产生了有限的单位化文本向量和可比较的图文分值；两张图加模型加载总计约 11 秒，峰值 RSS 约 4,103 MiB。**该结果未定义坏手真值，也不能推断 TI 比普通文本更能识别模糊或手部畸形。** 条件之间的自然基线不同，不能将某个余弦值直接当质量概率或跨条件公用阈值。

文本向量先经 Transformer 和投影后进入 CLIP 图文对齐空间；TI 的原始 8×768 token 输入不能直接与其他图像向量点积。视觉塔、文本塔、tokenizer、特殊 token、位置、池化和投影必须配套。本次用 OpenAI ViT-L/14 对齐链路，未证明它与 EasyNegative 实际训练时的全部 text encoder/clip-skip 和条件组合完全相同。SDXL 双编码器的两个向量分别对应各自文本塔，需要独立确认与所选双塔的配对关系。实验用多个伪 token 时，池化应定位真实 EOS；一些 CLIP 实现以 token ID 的最大值定位 EOS，向词表追加的新 token ID 可能更大，需避免误取伪 token。

本机 [Anima/WAI-Anima 的历史工作流](</home/xuyu/ComfyUI-Shared/ComfyUI重启复查-20261130/ComfyUI重启与故障复查.md:6>)已证实 `badhandv4`、`EasyNegativeV2` 与该 Anima 编码链不兼容。可先用 SD1.5 兼容编码器和同域 Anima/WAI 图片研究图像侧迁移；不要把这些 TI token 直接注入 Anima 或 EmbeddingGemma 2。

## 三种实验路径

| 路径 | 如何计算 | 哪些问题最重要 | 项目位置 |
|---|---|---|---|
| **A · CLIP 零样本向量** | 图像经匹配视觉塔；TI 在“相同模板＋注入的 token”经过匹配文本塔池化/投影，与图像余弦。对照有无 TI、好图/坏图自然语言以及 random token。 | 学得的向量是为生成条件优化的，方向、风格和可迁移性未知；SDXL 有双塔；手部在全图里可能过小。不同 TI 分数不直接比较。 | 先作研究插件，可批处理、缓存特征。 |
| **B · 扩散去噪相对误差** | 选与 TI 匹配的 SD1.5 原模型及 VAE；同一图像 latent、相同随机噪声和时间步，比较同模板下普通条件与注入 TI 条件的预测目标误差，跨多个 timestep／随机种子取统计。 | 误差差异需要验证符号，数值不是校准概率。原作者实现针对 epsilon 预测；v-prediction、flow 模型需重定义目标，条件编码、调度与 VAE 均要核实。原图压缩、VAE 重建和内容可能影响结果。 | 慢速离线研究，只对少量有争议图或训练样本对照。 |
| **C · 用标注训练缺陷向量** | 复用 A 的 TI 初始化或作为先验，训练冻结视觉塔上的小型分类头/可学习 prompt；亦可以蒸馏验证过的教师，采用同源分组留出。 | 验证初始化是否优于随机初始化或普通文字；标签噪声、风格域差和数据泄漏需单独记录。 | 在采够有授权、按可见性人工标注的样本后推进。 |

路径 A 最先评估。路径 B 的示意量：`L(c)=mean_{t,noise}(prediction_error(x_t,c))`，`L(普通条件)-L(注入负面 TI 的条件)` 为相对差。只有在训练模型的预测参数化、噪声目标和调度匹配时才计算对应误差；不要把 CFG 引导后的输出当已验证的似然概率。对“加入 TI”可能改变的语义和噪声误差，使用相同提示模板和时间／噪声，以纯文本、空条件及未相关的向量为控制。差值方向由校准数据决定。分类时将 TI 作为待检验的普通文本条件分别前向，不从已生成图片反推生成 seed；不要依赖把 TI 填入生成器的 `negative_prompt`（例如常见实现 CFG=1 时该分支可能不参与）。原论文 SD 实现使用的 VAE 缩放常数为特定模型配置，适配时读取所用 checkpoint 的配置。对 VP 噪声过程，若模型预测 `v=αε−σz₀`，需以 `ε̂=σzₜ+αv̂` 转换或正确计算目标；每个时间步的 ε-MSE 等于 `α² × v-MSE`，因此多时间步均匀平均两种误差并不等价。SDXL 还需配齐双文本塔、pooled 条件和 time IDs；flow／EDM 使用各自的噪声及目标定义。[扩散分类作者代码](https://github.com/diffusion-classifier/diffusion-classifier)

## 样本与验收

- **第一步 1–2 组走通链路。** 用一张手可见的原图和人工确认的坏手图，测试 TI 插入、向量归一化、可重复性和缓存。该步无准确率结论。再先用约 30 个提示组、每组 4–8 张，覆盖 Anima、WAI-Anima、可用的 SD1.5 / SDXL 生产图。每张记录 `手正常/异常/看不清/无手`、脸、其他硬伤、画风和文字；同一手部修复前后配对会更有判断力。
- **防止混淆。** 同提示、同 seed 或局部重绘派生图保持同一划分，按生成批次和底模记录；至少分别报告模型兼容域内 SD1.5 图与目标域 Anima/WAI 图。先确定冻结的校准集和留出集，阈值及任何分数方向只在校准集选择。
- **对比组。** 原始自然语言的 `bad hands` / `well drawn hands`、空或中性文本、与质量无关的 TI、EasyNegative／EasyNegativeV2、专项坏手 embedding（先查许可、核验训练底模与加载器）。已有 WD `bad_hands` 和 `bad_anatomy`、Q-ReAlign、部位检测＋人工复核为基线。路径 C 的训练版还要设随机初始化和未用 TI 的同结构基线。
- **真实工作目标。** 按正常和异常人工标签报告 AUPRC、ROC-AUC，按每百图固定复核额度报告严重坏手召回与精度，并列出同提示组的误排，随机抽查未检出图。按提示组估计不确定区间。全图与手／脸裁片、遮挡、手过小、草图与完稿分别报告；不可判定不能计作正常。
- **运行成本。** 记录模型／权重 hash、编码器、token 数、预处理、TI 上下文、精度、CPU／GPU、冷启动、每图热耗时、峰值内存及失败项。2026-12-05 实查显存约 1.9 GiB 空余，先 CPU 或 GPU 错峰；不要在生成任务期间装完整扩散模型。临时结果留在实验目录，并让样本映射可复核。
- **上线条件。** 同等人工复核数量下，加入 TI 有可复现的独立留出召回增益或显著减少需要查看的图，同时误筛率、延迟与资源符合预算。达不到则保留为可关闭的实验功能与研究记录。

## 面向后续开源扩展

优先比较本机 EasyNegative / EasyNegativeV2、badhandv4 和 SDXL 的 aidxlv05_neg；社区的 [bad-hands-5 元数据](https://huggingface.co/ZeroKelvin/embeddings/blob/c732eb8954c0b8354e7d2c03fb18af2fb6e58983/Neg%20Embeddings/bad-hands-5.civitai.info) 与 [FastNegativeV2 元数据](https://huggingface.co/ronghua/Embedding/blob/main/FastNegativeV2.civitai.info) 均标为 SD 1.5 TextualInversion，可以按手部专项和通用负面两类纳入候选。候选的训练目标与文件标签不代表识别能力，尚需核实原始权重的来源、许可与实验结果。

为不同平台的 TI 建一个由调用方显式指定来源及许可的资产目录，记录文件 hash、格式、词向量数、编码器族、作者意图、授权和验证状态。平台展示名、关键词、下载量用于发现候选，不作为可检出缺陷的证据。推荐权重前分别核实模型本体、依赖编码器和数据许可。优先读取 `safetensors`；对于 `.pt` 等文件按安全的纯权重加载方式处理。

两个项目分工：VQX 接实验性 TI-CLIP / TI-扩散适配器、独立信号、缓存和评估；ComfyUI-VQX 暴露检测与证据回读工作流。现有质检结果、TI 产生的观察、生成时实际使用的负面条件分别记录，统一在对照报告里关联。
