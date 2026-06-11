# IEEE Conference Paper

## 项目结构

```
MyPaper/
├── main.tex                 # 主文档
├── chapters/                # 论文章节
│   ├── related_work.tex     # 相关工作
│   ├── methodology.tex      # 方法
│   ├── experiments.tex      # 实验
│   ├── results.tex          # 结果
│   └── conclusion.tex       # 结论
├── references/              # 参考文献
│   └── references.bib       # BibTeX 数据库
├── figures/                 # 图片目录
├── tables/                  # 表格数据
├── build/                   # 编译输出
└── README.md               # 本文件
```

## 编译方式

### 方式1：使用 VS Code LaTeX Workshop
1. 在 VS Code 中打开 `main.tex`
2. 点击右上角 "Build LaTeX project" 按钮（或 Ctrl+Alt+B）
3. 查看 build 目录中的 PDF

### 方式2：命令行编译
```bash
pdflatex -interaction=nonstopmode -output-directory=build main.tex
bibtex build/main
pdflatex -interaction=nonstopmode -output-directory=build main.tex
pdflatex -interaction=nonstopmode -output-directory=build main.tex
```

### 方式3：使用 Makefile（推荐）
```bash
make          # 完整编译
make clean    # 清理临时文件
make view     # 编译并打开PDF
```

## 修改说明

1. **修改标题和作者**：编辑 `main.tex` 中的 `\title{}` 和 `\author{}` 部分

2. **添加参考文献**：在 `references/references.bib` 中添加条目，然后在正文用 `\cite{key}` 引用

3. **添加图片**：放在 `figures/` 目录中，使用：
   ```latex
   \includegraphics[width=0.5\textwidth]{figures/example.pdf}
   ```

4. **添加章节**：在 `chapters/` 中创建 `.tex` 文件，然后在 `main.tex` 中添加 `\input{chapters/filename}`

## 模板特性

- ✅ IEEE Conference 官方格式
- ✅ 双栏布局（会议论文标准）
- ✅ 支持复杂数学公式（AMS-LaTeX）
- ✅ 自动参考文献管理
- ✅ 代码高亮支持
- ✅ 交叉引用支持
- ✅ 严格页数限制（通常 8 页）
- ✅ 中英文混排支持

## 重要提示

- **页数限制**：通常限制在 8 页以内（含参考文献）
- **双栏格式**：会议论文采用两栏排版
- **摘要长度**：150-250 字为宜
- **图表质量**：确保清晰，合理排版

## 投稿清单

- [ ] 修改标题和作者信息
- [ ] 完善摘要和关键词
- [ ] 填充各章节内容
- [ ] 添加参考文献
- [ ] 检查页数（不超过 8 页）
- [ ] 验证格式和引用
- [ ] 运行拼写检查
- [ ] 生成最终 PDF 投稿

## 常用命令

| 功能 | LaTeX 命令 |
|------|-----------|
| 引用文献 | `\cite{key}` |
| 引用图表 | `\ref{fig:label}` / `\ref{tab:label}` |
| 数学公式 | `$$..$$` 或 `\equation` 环境 |
| 代码块 | `\begin{lstlisting}...\end{lstlisting}` |
| 脚注 | `\footnote{text}` |

## 帮助

- [IEEE Trans 文档](https://www.ieee.org/)
- [LaTeX 文档](https://www.ctan.org/)
- [Overleaf 教程](https://www.overleaf.com/learn)
