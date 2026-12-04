# VQX 图像质量检测引擎

VQX 面向 AI 生成图像提供本地检测。本轮交付从目录扫描到 CPU 像素尺寸观察的链路，输出可交给 ComfyUI-VQX 回读。运行只需要 Python 3.11+ 和 Pillow 10+。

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

## JSONL 交接

将 [observations.jsonl](examples/dimensions/observations.jsonl) 或本机新生成的观察结果交给 ComfyUI-VQX。每行是一个 UTF-8 JSON 对象。消费者按 `schema` 识别 `Observation/v1`，遇到未知主版本给出错误，可忽略新增字段。

| 字段 | 首轮约定 |
| --- | --- |
| `schema` | `Observation/v1` |
| `asset` | `sha256:` 加原文件字节的 SHA-256 摘要，以 64 个小写十六进制字符表示 |
| `detector`、`dimension` | `dimensions`、`image.size` |
| `status`、`value` | `ok` 时为 `{"width":32,"height":18}` 形式的整数像素值。`error` 时 `value` 为 `null`，`error` 为非空字符串。 |
| `sources`、`source` | 可选的追溯字段。`sources` 保存根目录下的所有来源相对路径，成功时 `source` 记录此次读取的来源。可与同一 `asset` 的清单行关联。 |

[manifest.jsonl](examples/dimensions/manifest.jsonl) 提供 `Manifest/v1` 样例。每个内容哈希占一行，`root` 按清单文件所在的目录解析，`sources` 按 `root` 解析。移动文件时可保持两者相对位置，或重新扫描。目录扫描递归选取文件名后缀为 PNG、APNG、JPEG/JPG、WebP、GIF、BMP 的普通文件，匹配时忽略大小写，跳过子项中的符号链接。图片按实际内容解码。尺寸取 Pillow 读取到的原始画布大小，直接保留 EXIF 旋转前的宽高。Pillow 无法校验或解码的图片逐项记录失败。

原文件被替换或移除后，检测会依次尝试清单中仍与哈希匹配的来源。所有来源均不可用时生成单项错误。单项错误随其余结果一起输出，命令仍可正常完成。目录读取失败、坏清单或写入失败会返回非零状态。输出在整次命令完成后以同目录临时文件替换。空批次输出空文件。相同输入和路径布局下重跑按同一顺序覆盖结果，每次重新计算。

## 下个里程碑

继续完成 E1 的批次事务。接入显式来源清单和 SQLite，验证并发提交仅保留一条成功观察，以及中断后能够从待办项恢复。随后由 E2 继续接入首个插画审美模型与复核链路。
