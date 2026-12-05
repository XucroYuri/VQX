# VQX 的 embedding：本机证据与适用边界

核查时间：2026-12-05。本记录补充[模型库审计](./VQX-模型库审计与开源调研-20261204.md)中对 EmbeddingGemma 2、SigLIP2 和 WeMM 的简要说明，并新增 ComfyUI 文本反演的定位。负面 TI 如何接视觉编码器用于筛图见[专项研究方案](./VQX-负面Embedding筛图研究方案.md)。现阶段引擎已有基础尺寸和 WD 标签检测，以下向量功能仍需对应开发会话接入与验收。

## 一、两类完全不同的资产

- **ComfyUI 文本反演 embedding** 是训练后的一组提示词向量，注入兼容的生成模型文本编码过程；用于负面提示时影响出图。它本身不会输入一张生成图并输出坏手概率。少量词向量也可表达正面概念，具体作用取决于训练和插入的条件分支。[ComfyUI 官方说明](https://github.com/comfy-org/docs/blob/main/built-in-nodes/ClipTextEncode.mdx)
- **EmbeddingGemma 2 / WeMM / SigLIP2 / CCIP** 等是用于检索、相似度或对应视觉任务的编码器，运行后产生图像／文本向量或距离。相似度回答“更像哪组参照或文字”，不能直接视为畸形概率或审美分。将嵌入与专门的人类评分标签配对训练后可以形成新的预测器，但要用独立留出集验证其目标。

## 二、本机负面 embedding

本机有效搜索路径由 [extra_model_paths.yaml](</mnt/AIGC/apps/comfyui/ComfyUI/extra_model_paths.yaml:5>) 指向热库 [embeddings](</mnt/AIGC/ai/comfyui/models/embeddings>)。2026-12-05 静态盘点有 9 个权重文件名，按完整 SHA-256 是 7 种内容；`EasyNegative` 和 `NG_DeepNegative` 分别存在大小写重复文件名。只记录现状，不对用户资产做去重。

| 本机条目 | 已有证据 | 可用结论 |
|---|---|---|
| [EasyNegative](</mnt/AIGC/ai/comfyui/models/embeddings/easynegative.md>) | 本机模型说明标 SD 1.5；文件头为 8×768。 | 可作为兼容 SD1.5 家族出图的可选负面条件，实际收益按模型和工作流对照。 |
| [EasyNegativeV2](</mnt/AIGC/ai/comfyui/models/embeddings/EasyNegativeV2.md>) | 文件头为 16×768；转载说明自身称区别不明。 | 需要按原来源查兼容性并对照，同名升级不代表测试更好。 |
| [badhandv4](</mnt/AIGC/ai/comfyui/models/embeddings/badhandv4.md>) | 作者介绍用于生成时负面提示以尝试改善手部，说明也提醒效果可能变差。 | 属于生成控制，不是检测器；手部改善率和风格损失均需相同底模与提示下实测。 |
| [NG_DeepNegative_V1_75T](</mnt/AIGC/ai/comfyui/models/embeddings/NG_DeepNegative_V1_75T.md>) | 本机说明标 SD 1.5，建议置于 negative prompt。 | 为兼容旧工作流保留，不能假设所有底模都有效。 |
| [aidxlv05_neg](</mnt/AIGC/ai/comfyui/models/embeddings/aidxlv05_neg.md>) | 本机文件 SHA-256 与[作者发布资料存档](https://huggingface.co/LarryAIDraw/aidxlv05_neg/blob/da249cfd9f2f4057f0885428504075390430f8b0/Useful%20Quality%20Embeddings%20XL%20-%20v0.5%20Stable%20Diffusion%20Embedding%20Civitai.txt)对应。原发布列 SDXL 1.0，作者说明在 AIDXL v0.5 上测试；文件头有 `clip_l` 16×768 和 `clip_g` 16×1280。 | 可进入 SDXL 家族的兼容与效果对照；WAI-Illustrious 等具体权重的收益尚未验证，WAI-Anima 属另一编码体系。 |

**本机 Anima 有过实际不兼容。** 2026-11-30 故障记录指出旧负面分支插入 `badhandv4` 与 `EasyNegativeV2`，768 维向量使 Anima 的 T5 适配器收到非预期输入，修复工作流在编码前过滤这两个引用。当前 [Anima 画布](</mnt/AIGC/apps/comfyui/ComfyUI/user/default/workflows/01_图像生成/Anima/Anima-文生图-4步.json>)仍保留原始负词，经过过滤节点再送入采样；从全文搜到旧词不代表它们在执行链里被加载。当前机器上的 [WAI-Anima](</mnt/AIGC/ai/comfyui/models/unet/anima/waiANIMA_v10Base10.md>) 也明确使用 Qwen 0.6B 文本编码器；“WAI”是系列名称，实际家族要按具体权重和工作流判定。前述实验不能替其他 WAI 分支证明兼容或不兼容。[故障及修复记录](</home/xuyu/ComfyUI-Shared/ComfyUI重启复查-20261130/ComfyUI重启与故障复查.md:6>)

ComfyUI-VQX 可以把支持明确的负面 embedding 加入**生成前兼容检查**：判断当前权重、编码器和 token 注入链，输出可用／不兼容／未确认和原因。A/B 改善实验在兼容底模上固定提示、权重、采样器、步数、CFG 和多组种子；由独立的人手标注比较严重坏手率、被保留率和风格漂移，计入重试与耗时。CFG=1 或工作流未使用负面分支等情况单列，先确认负面条件确实影响采样。保留清单、原图和人审结果，方便撤销。

## 三、本机 EmbeddingGemma 2

[本地官方模型卡](</mnt/AIGC/models/huggingface/google/embeddinggemma-2/README.md:33>) 记载：Apache-2.0，总 740M 参数，图文音视频原生共享 768 维空间，可裁为 512/256/128 维并重新归一化。本机完整权重为 1,488,915,288 字节；关闭音频编码器后图文链按模型卡为约 440M 参数。CPU 推荐 FP32，支持 BF16 的设备用 BF16；官方明确指出 FP16 可能导致 NaN 或静默退化。余弦相似度与距离、提示前缀、裁图及归一化方式都要随向量记录。[官方模型卡](https://huggingface.co/google/embeddinggemma-2)

**本机已经实际用于图库。** [image-triage 封装](</mnt/AIGC/apps/image-triage/models.py:69>)将输入图编码为归一化向量。现存 27,289 条候选图向量和 4,283 条参考库向量（各自 768 维）；索引行数与数据长度一致，向量范数抽查无异常，187 是角色候选表大小，清单实际含 185 个不同角色键。注意两个以 `.npy` 命名的图库向量文件实际上是 **raw float32**，并无 NPY 文件头；其 JSONL 是逐行索引，不能直接 `np.load`。旧文本原型文件才是标准 NPY。[本机批量写入实现](</mnt/AIGC/apps/image-triage/embed_batch.py:50>)

[既有校准结果](</mnt/AIGC/apps/image-triage/data/calib.json:2>)对参考库按路径哈希分五折，图对图 kNN 的角色 Top-1 加权平均约 **64.6%（4,283 张）**。这证明了可运行及在现有图库中可做召回，不能当成跨题材泛化准确率：路径划折未按种子、生成批次或近重复聚合；本轮检测到一组完全相同的向量跨折，但原路径当前不可访问，不能据此确认原文件是否相同。

历史脚本还存在两处需注意的评估口径：

1. [calibrate.py](</mnt/AIGC/apps/image-triage/calibrate.py:93>) 的融合权重直接在每个测试折上网格选择，与其文件头的“仅训练折拟合”描述不一致；门限也从同一批折外结果中扫描。因此输出的融合与门控指标不是独立测试结果。
2. [decide.py](</mnt/AIGC/apps/image-triage/decide.py:227>) 实际把字符／作品相似度阈值至少提高到 0.86；[calib.json](</mnt/AIGC/apps/image-triage/data/calib.json:77>) 中 0.70 门限对应的 93.71%／27.1%（精度／覆盖率）不能直接移给 0.86 规则。后续应重新分开阈值校准集与独立测试集。

旧的 [review-score](</mnt/AIGC/apps/image-triage/review-score.Uz84DdLY/score.py:63>) 还比较过图像与“目标描述／反例描述”的余弦差，用固定分段映射序数分并明确标 `provisional`。这是可尝试的文本对照信号，分数不是标定后的质量概率，需在人工真值上验证。旧缺陷试验在 1,069 张生成图上计算四种坏图描述对好图描述的最大相似度差，中位数 −0.001、5%／95% 分位为 −0.024／0.030，与 WD 的模糊、坏手、水印标签分数 Pearson r 分别为 0.032／0.127／0.149。这是与模型标签的弱代理对照，不能作为对人工坏手真值的准确率。[历史探针结果](</mnt/Dev/code/local/reference-review-studio-handover-20261128/session/transcript.md:1956>)

另一个历史复核的 30 张表情图在既定三星彩排门槛下全图为 0/30、改脸部裁片为 18/30，彼时没有人工星级与模型证据的校准配对。因此既不能把阈值通过数视为识别准确率，也应将裁片和全图作为独立输入并做人工标注比较。[评审台记录](</mnt/Dev/code/local/reference-review-studio-handover-20261128/private-project-metadata/progress.md:5>)

PhotoSearch 有独立的本机图文和图图冒烟：公开三图中，中文查询与同图检索均将目标图排首位；另有真实图库 317 张成功入索引，但这不构成 317 张检索准确率试验。[实际验证记录](</media/xuyu/APP-SSD/Code/Research/PhotoSearch_EmbeddingGemma2/VERIFICATION.md:11>) 另一项目还对“军服人像”做了三图文本对照，验证筛选链路可用。[训练集准备记录](</mnt/Dev/code/local/lora-dataset-studio/docs/automatic-image-preparation.md:28>)

本机不同视觉编码器还需区分完整双塔与单独视觉塔：WeMM-Embedding-2B 输出 2,048 维，处理图文视频，无原生音频；现有 SigLIP2 SO400M patch14/384 快照包含图文双塔，patch16/512 文件为视觉塔。后者用于以文搜图还需要与权重匹配的文本塔和处理器。[本机 WeMM 模型卡](</mnt/AIGC/ai/comfyui/models/LLM/HF/models--tencent--WeMM-Embedding-2B/snapshots/bbd6cd4bf52cfc6716f752a2df80b2706720bd95/README.md:24>)

## 四、何时选择哪个编码器

| 问题 | 优先基线 | 再对照 | 验收指标 |
|---|---|---|---|
| 给定文字找图库、图找相似内容 | 本机 EmbeddingGemma 2；缓存和索引可复用 | 本机 WeMM-Embedding-2B；SigLIP2；Qwen3-VL-Embedding 2B 为候选，专门权重尚未在本次检查的热库里找到 | 固定筛选条件的 Recall@K、Precision@K、冷／热时间、显存和索引体积。WeMM 作者 MMEB-v2 汇总中 2B 对应 Image 79.6、Qwen 2B 75.0；这不是与本机 Gemma 的同一批样本对照。[WeMM](https://github.com/Tencent/WeMM-Embedding) · [Qwen3-VL Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding) |
| 漫画人物身份是否一致 | 本机 Gemma 图像近邻作为初筛 | CCIP 单角色，及 WD 已知角色标签；多人先定位与裁剪 | 角色召回、同服不同人误认、换装同角色漏检、遮挡未知率。每个模型采用独立阈值。[CCIP 模型说明](https://dghs-imgutils.deepghs.org/main/api_doc/metrics/ccip.html) |
| 相同画面缩放、裁剪或角标 | SHA-256 精确副本 + 现有 Gemma 候选 | pHash、SSCD、局部几何配准；保留可展开的相近版本 | 近重复候选召回、误合并；不同表情、手部修复和换姿保留为不同图。 |
| 画质、审美和肢体缺陷 | Q-ReAlign／动漫审美、HPS、WD＋部位检测及复核 | Gemma 的文本对照或局部参照作为实验辅助 | 在相同浏览预算下的人工保留覆盖率、严重缺陷漏检与误报；余弦数值不当作质量分。 |

同维数的两个模型也可能处于不同坐标系。模型权重、修订号、预处理、提示词前缀、裁片和维度变化，都需要各自版本化索引；换模型需重建或并行索引，避免沿用旧余弦门限。对于 Gemma 的 MRL，从 768 截断后重新 L2 归一化；先以 768 为基线，分别验证 512 和 256 的速度、空间与 Recall 损失，再决定是否下调。

## 五、落地到两个开发会话

VQX 增加可选 `embedding` 能力层：资产 → 全图／局部向量 → 向量索引／检索 → 分数、候选和理由。生成模型兼容检查作为独立的 `preflight` 输入模型资产和工作流。输出保留 `model/revision`、媒体内容哈希、预处理／裁片、文本前缀、归一化和维度，不对不同后端余弦分数直接比较；低置信与未知分开。ComfyUI-VQX 可分别提供图库检索、相似候选查看、参考主体比对、生成前资产检查节点，调用同一引擎而不重复载权重。

在持有内容使用权限的 Anima/WAI 样本上，将同提示、同种子近重复和局部重绘聚为同一组，再拆校准／留出组。选检索时同时测常见主体、换装、同服不同人、构图近似但手部不同、多人物与遮挡；测单图缺陷时用人工确认的坏手、正常和不可见样本。各后端分别记录准确率、检索召回率、误合并、运行费用和边界后，才决定更换默认后端。
