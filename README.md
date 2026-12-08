# PriSM-CD

## 安装

使用 Python 3.11，进入实验代码目录并安装依赖：

```bash
cd code
python -m venv .venv
```

Windows PowerShell 激活环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux 激活环境：

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

## 运行

基模型：

```bash
python run.py -ds SHNUV3 -mn ncd -e 100 -g cpu
python run.py -ds NIPs2020 -mn mirt -e 100 -g cpu
python run.py -ds XES3G5M -mn kancd -e 100 -g cuda
```

PriSM-CD 增强版（以 NCD 为例，普通版用 `ncd`，增强版用 `ncd_prism_cd`）：

```bash
python run.py -ds SHNUV3 -mn ncd_prism_cd -e 100 -g cuda --use-student-kcd-align true --use-item-kcd-align true --student-kcd-align-local true --item-kcd-align-local true --student-kcd-align-lambda 0.02 --item-kcd-align-lambda 0.01
```

`-ds` 可选 `SHNUV3`、`NIPs2020`、`XES3G5M`。`-g cpu` 使用 CPU，`-g cuda` 使用 GPU，GPU 运行需安装匹配的 CUDA 版 PyTorch。

运行 PriSM-CD 时需保留命令中的对齐开关。

更多模型与参数见 [代码运行说明](code/README.md)，或执行：

```bash
python run.py --help
```
