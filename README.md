# VQX 图像质量检测引擎

VQX 面向 AI 生成图像提供本地检测。尺寸链路输出可交给 ComfyUI-VQX 回读，运行需要 Python 3.11+ 和 Pillow 10+。另有使用本地 ONNX 权重的 WD 实验检测器。

## 复跑联调小样

本机已有 Python 和 Pillow，可直接在仓库根目录运行。

```sh
PYTHONPATH=src python3 -m vqx scan examples/dimensions/images --out examples/.run/manifest.jsonl
PYTHONPATH=src python3 -m vqx detect --manifest examples/.run/manifest.jsonl --detector dimensions --out examples/.run/observations.jsonl
cmp examples/.run/observations.jsonl examples/dimensions/observations.jsonl
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

安装包后可直接使用 `vqx` 命令。`python3 -m pip install .` 可在已激活的虚拟环境内安装。

```sh
vqx scan DIR --out MANIFEST
vqx detect --manifest MANIFEST --detector dimensions --out OBS
```

扫描应报告 `assets=2 sources=3`，检测应报告 `ok=1 error=1`。两个内容相同的文件得到一条 `32 × 18` 观察，截断的 PNG 得到一条带原因的 `error`。`cmp` 通过时无输出。

## 只扫描指定文件

将相对于 `DIR` 的路径写入一个 UTF‑8 JSON 数组。例如，从样例目录选出两份相同内容的图片。

```json
["tile.png", "versions/tile-copy.png"]
```

```sh
vqx scan DIR --sources LIST.json --out MANIFEST
```

显式扫描直接读取列表中的普通文件，文件名可以没有图片后缀。重复路径计一次，相同内容的不同路径会保留在同一资产中。路径不能是绝对路径，不能包含 `..`，也不能经过 `DIR` 下的符号链接。任一指定来源无效或无法读取时，命令返回非零，保留上一次完整的清单。空数组生成空清单。选择的来源与目录扫描相同时，两种方式生成相同的 `Manifest/v1`，可交给同一个检测命令或状态库。

## JSONL 交接

将 [observations.jsonl](examples/dimensions/observations.jsonl) 或本机新生成的观察结果交给 ComfyUI-VQX。每行是一个 UTF-8 JSON 对象。消费者按 `schema` 识别 `Observation/v1`，遇到未知主版本给出错误，可忽略新增字段。

| 字段 | 首轮约定 |
| --- | --- |
| `schema` | `Observation/v1` |
| `asset` | `sha256:` 加原文件字节的 SHA-256 摘要，以 64 个小写十六进制字符表示 |
| `detector`、`dimension` | `dimensions`、`image.size` |
| `status`、`value` | `ok` 时为 `{"width":32,"height":18}` 形式的整数像素值。`error` 时 `value` 为 `null`，`error` 为非空字符串。 |
| `sources`、`source` | 可选的追溯字段。`sources` 保存根目录下的所有来源相对路径，成功时 `source` 记录校验该观察时读取的来源。可与同一 `asset` 的清单行关联。 |

[manifest.jsonl](examples/dimensions/manifest.jsonl) 提供 `Manifest/v1` 样例。每个内容哈希占一行，`root` 按清单文件所在的目录解析，`sources` 按 `root` 解析。移动文件时可保持两者相对位置，或重新扫描。目录扫描递归选取文件名后缀为 PNG、APNG、JPEG/JPG、WebP、GIF、BMP 的普通文件，匹配时忽略大小写，跳过子项中的符号链接。图片按实际内容解码。尺寸取 Pillow 读取到的原始画布大小，直接保留 EXIF 旋转前的宽高。Pillow 无法校验或解码的图片逐项记录失败。

默认每次重新计算。原文件被替换或移除时，检测会依次尝试清单中仍与哈希匹配的来源。所有来源均不可用时生成单项错误，随其余结果一起输出。目录读取失败、坏清单或写入失败会返回非零状态。整批完成后以同目录临时文件替换输出。空批次输出空文件。

## WD 图像标签实验

使用本地 `model.onnx` 和 `selected_tags.csv` 运行 CPU 检测。可安装可选依赖 `python3 -m pip install '.[wd]'`，或使用已有 NumPy 和 ONNX Runtime 的 Python 环境。

```sh
vqx detect --manifest MANIFEST --detector wd-tags --model-dir DIR --out OBS
```

输出使用 `Observation/v1`，其中 `detector=wd-tags`、`dimension=image.tag_signals`。成功值包含词表中 `bad_hands`、`bad_anatomy`、`watermark` 的原始概率，范围为 0–1。`provenance` 记录 ONNX 和 CSV 的 SHA‑256，以及预处理、运行器、提供器、Pillow 与 NumPy 版本。坏图和动画逐项报告 `error`。ComfyUI-VQX 的 `VQX Load Observations` 可回读 WD 与尺寸观察。

预处理沿用本机图库工具的 CPU WD 路径。读取原始画布并转 RGB，丢弃透明度，白边居中补成正方形，经 Pillow bicubic 缩放后转换为 BGR float32。补边后的画布仍受 Pillow 像素预算约束。`bad_hands` 和 `bad_anatomy` 是模型的标签响应，可用作人工复核线索。真实缺陷的命中率及自动筛选阈值仍需人工标注评估。

`--threads N` 设置 WD 运行每个算子可用的 CPU 线程数，默认 2。结果的 `provenance.intra_op_threads` 记录实际配置。同一批次的检测、续跑和 `status` 使用同一个线程数，以便读到对应的检查点。省略该选项和显式传入 `--threads 2` 使用相同的批次键。

## 中断后继续检测

```sh
vqx detect --manifest MANIFEST --detector dimensions --out OBS --state BATCH.sqlite
vqx detect --manifest MANIFEST --detector wd-tags --model-dir DIR --out WD_OBS --state BATCH.sqlite
```

`--state` 在本地 SQLite 文件中逐条保存成功观察。同一批次的身份取决于有序的资产、解析后的来源根目录、有序来源列表、检测器修订及 Pillow 版本与解码设置。WD 还绑定权重和词表的 SHA‑256、预处理和运行器配置。清单字段的排版和输出位置可以变更，两种检测器可共用一个状态库。

首次运行或有缺项时，检测并保存当前能校验的成功项。两次并发提交可能都解码同一缺项，由先提交的成功观察决定最终使用的值和来源。发布前会用已提交的成功观察替换该批次过时的错误。WD 全命中时读取本地权重和词表以确认身份，再从库恢复报告，ONNX 会话和推理仅在存在缺项时运行。

可以从已有成功观察的 `provenance.model` 取得完整 SHA‑256，并用 `--weights-sha256 HASH` 选择对应的 WD 快照。

```sh
vqx detect --manifest MANIFEST --detector wd-tags --model-dir DIR --weights-sha256 HASH --out WD_OBS --state BATCH.sqlite
vqx status --manifest MANIFEST --detector wd-tags --model-dir DIR --weights-sha256 HASH --state BATCH.sqlite
```

该选项以指定摘要选择历史模型批次。全命中时，回读仅需同一词表和运行环境，权重文件可以暂时离线。若有缺项，程序会校验当前权重的实际字节与指定摘要，匹配后才推理和提交。省略该选项时，程序按当前权重内容自动确定批次。

进程中断或发布 JSONL 失败后，用同一清单和状态库重跑。失败项重新尝试，已提交的成功项直接复用，`source` 保留当时校验的来源。即使图片随后被移除或替换，之前的成功观察仍属于该批次快照。需要检查当前源文件时，按默认方式运行或重新扫描。SQLite 状态文件及同名的 `-journal`、`-wal`、`-shm` 路径留给该状态库使用。恢复时保留这些文件并使用同一状态库路径。

## 查看批次进度

```sh
vqx status --manifest MANIFEST --state BATCH.sqlite
vqx status --manifest MANIFEST --detector wd-tags --model-dir DIR --state BATCH.sqlite
```

命令输出一条 `Job/v1` JSON。`batch` 与带状态检测使用同一批次键。默认查询 `dimensions`，WD 查询按给定模型和词表定位批次。`total` 是清单中的资产数，`ok` 是查询时已提交的成功数，`pending` 是两者之差。失败项仍计入 `pending`。所有资产都有成功记录时 `status` 为 `complete`，其余为 `pending`。最终 JSONL 由 `detect` 发布，调用方可结合命令结果和报告判断交付是否就绪。

查询可在检测期间执行，以只读方式打开状态库。缺少状态库时返回零条成功记录，同时保留现有目录布局。对已有的 WAL 模式库，SQLite 可能为并发读取建立或更新旁文件。若进程中断留下必须恢复的 SQLite 日志，查询返回非零并提示续跑检测。用同一清单和状态库执行 `detect --state` 即可恢复并继续。

ComfyUI-VQX 的 `VQX Submit Batch` 和 `VQX Batch Results` 可在 CPU 队列中提交、续跑和回读尺寸批次。两个节点沿用引擎的 `Job/v1` 批次键，重启后仍可用原 ID 查找 SQLite 进度和已发布的 JSONL。Python 调用 `scan_batch(directory, output)` 可生成清单并返回尺寸检测的完整 `sha256:…` ID。调用 `detect_dimensions(..., state=..., expected_batch=...)` 时，引擎以本次检测的条目计算批次键，匹配后才打开数据库。[节点用法](../ComfyUI-VQX/README.md#在节点中运行尺寸批次)

## 下个里程碑

继续核对首个插画审美模型的权重、等效性和复核链路。
