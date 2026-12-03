# SLMCD 实验代码

本目录为独立上传副本。主入口为 `run.py`，内部调用 `experiments/main_new.py`。原始工作目录不受影响。

## 结构

- `models/`：主入口依赖的模型和本地实现。
- `experiments/`：训练、语义资源构造、数据划分、对齐模块和批量调度代码。
- `data/`：原项目 data 目录内的实验数据、数据划分、语义文件、映射和输入向量。没有重新划分数据。
- 不包含历史实验结果、训练权重、论文图片或 LLM 调用日志。

## 环境与运行

推荐 Python 3.11。新建虚拟环境后使用该环境的 Python：

```bash
python -m pip install -r requirements.txt
python run.py --help
python run.py -ds SHNU -mn def -e 1 -g cpu --run-tag check
python run.py -ds SHNU -mn kancd_sem -e 100 -g cuda --seed 2026 --run-tag full
```

PyTorch 的 CUDA 版本请按目标机器和官方安装说明选择。CPU 验证不代表完整实验收敛。训练生成的 logs/ 和 model/ 已被忽略。
主入口默认模型为 MIRT；请显式传入模型和数据集。模型参数与消融开关以 `--help` 为准。

## 数据与复现边界

保留所有现有 data 子目录，不擅自选择正式版本。NIPs2020 各版本 concept_cnt 存在 86/388 差异，不能混用数据与语义映射。
XES3G5M 缺少默认名称 kc_map.json；语义训练前需确认 kc_routes_map.json 的结构及概念顺序，不能直接改名或关闭校验后宣称严格复现。
学生/习题冷启动数据保留，但本次主线发布尚不包含独立冷启动训练入口；不要据此宣称冷启动已验证。
已修复主入口向 NCD/KaNCD 传入不支持参数导致的启动失败。对不支持的非默认选项明确报错，不静默改变实验；KaNCD 新版不支持 KCD 对齐/学生先验正则扩展，请使用实际实现这些功能的其他模型分支。
原始 LLM 调用脚本未纳入：预生成语义已经随数据提供；历史调用脚本存在密钥配置风险，需要单独清理后发布。
论文画图脚本未纳入，部分图表代码可能内嵌历史指标。

## 上传

只上传本目录内容，不要在父目录 D:/AIproject 执行 git add .。
已在本目录初始化独立 Git 仓库，尚未配置远端、提交或推送。发布前请确认教育数据、语义文本和第三方数据的匿名化与再分发授权；私有仓库也不替代授权。
单个数据文件若超过平台限制，应使用 Git LFS。不要为忽略结果而屏蔽全部 CSV/JSON/JSONL，这些也是实验输入。
第三方模型与 EduCDM 的原作者许可仍然适用，不在此擅自添加统一开源许可。
