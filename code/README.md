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
python run.py -ds SHNUV3 -mn def -e 100 -g cpu
python run.py -ds NIPs2020 -mn mirt -e 100 -g cpu
python run.py -ds XES3G5M -mn kancd -e 100 -g cuda
```

模型参数：`def`（NCD）、`irt`、`mirt`、`gddina`、`kancd`、`acd`、`kan2cd`、`kan2cd_e_q`、`kan2cd_e_fast`、`orcdf`、`dmc_strict`。

## 训练语义增强模型

```bash
python run.py -ds SHNUV3 -mn kancd_edu_sem -e 100 -g cuda --use-student-kcd-align true --use-item-kcd-align true --student-kcd-align-local true --item-kcd-align-local true --student-kcd-align-lambda 0.02 --item-kcd-align-lambda 0.01
```

同一命令的 `-ds` 可替换为 `NIPs2020`。XES3G5M 目前请运行基模型；语义训练需要先提供与其 865 维 Q 矩阵一致的 `kc_map.json`，通过 `--kc-map-file` 指定文件名。支持双侧对齐的模型参数为 `ncd_edu_sem`、`kancd_edu_sem`、`irt_sem`、`mirt_sem`、`orcdf_sem`、`dmc_sem_stable`。

## 参数与输出

```bash
python run.py --help
python run.py -ds SHNUV3 -mn def -e 1 -g cpu --seed 2026 --run-tag check
```

`-e` 设置训练轮数，`-b` 设置批量大小，`-lr` 设置学习率，`--seed` 设置随机种子。运行日志保存在 `code/logs/`，模型权重保存在 `code/model/`。
