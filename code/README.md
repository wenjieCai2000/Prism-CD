# 运行实验

## 安装

使用 Python 3.11。在 `code/` 目录执行：

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux：

```bash
source .venv/bin/activate
```

安装依赖：

```bash
python -m pip install -r requirements.txt
```

## 训练基模型

`-ds` 选择 `SHNUV3`、`NIPs2020` 或 `XES3G5M`；`-g cpu` 使用 CPU，`-g cuda` 使用 GPU（需安装匹配的 CUDA 版 PyTorch）。

```bash
python run.py -ds SHNUV3 -mn ncd -e 100 -g cpu
python run.py -ds NIPs2020 -mn mirt -e 100 -g cpu
python run.py -ds XES3G5M -mn kancd -e 100 -g cuda
```

模型参数：`ncd`、`irt`、`mirt`、`gddina`、`kancd`、`acd`、`kan2cd`、`kan2cd_e_q`、`kan2cd_e_fast`、`orcdf`、`dmc`。

## 训练 PriSM-CD 增强版

普通版与 PriSM-CD 增强版的模型参数对应如下：

| 普通版 | PriSM-CD 增强版 |
| --- | --- |
| `ncd` | `ncd_prism_cd` |
| `kancd` | `kancd_prism_cd` |
| `irt` | `irt_prism_cd` |
| `mirt` | `mirt_prism_cd` |
| `orcdf` | `orcdf_prism_cd` |
| `dmc` | `dmc_prism_cd` |

以 NCD 为例：

```bash
python run.py -ds SHNUV3 -mn ncd_prism_cd -e 100 -g cuda --use-student-kcd-align true --use-item-kcd-align true --student-kcd-align-local true --item-kcd-align-local true --student-kcd-align-lambda 0.02 --item-kcd-align-lambda 0.01
```

`-mn` 可替换为表中的其他增强版名称。仅更换模型名不会自动开启对齐，需保留命令中的对齐开关；可显式设为 `false` 运行消融。

## 参数与输出

```bash
python run.py --help
python run.py -ds SHNUV3 -mn ncd -e 1 -g cpu --seed 2026 --run-tag check
```

`-e` 设置训练轮数，`-b` 设置批量大小，`-lr` 设置学习率，`--seed` 设置随机种子。运行日志保存在 `code/logs/`，模型权重保存在 `code/model/`。
