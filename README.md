# MovieLens 分析 Agent · 实验五

迭代三复用迭代一的 Hadoop 清洗净表与时间切分，以及迭代二的分类、用户画像、群体与降维产物。在同一版训练期电影知识图谱上，工作台支持推荐、社区发现和链接分析。可以用中文提问和追问，比较两种算法，并下载带版本和证据的结果。图谱工作台无需 API 密钥。

| 功能 | 已实现算法 | 页面输出 |
| --- | --- | --- |
| 电影推荐 | 基于内容的推荐、Item-Item 协同过滤 | 排名、得分、共享类型或共同高分记录 |
| 图挖掘 | 节点相似度 K-Means、Louvain | 社区归属、代表电影、子图和模块度 |
| 链接分析 | PageRank、主题敏感 PageRank | 电影排序、分数含义、收敛和运行开销 |

实测图谱包含 **5,390 位用户、3,662 部电影、18 种类型及 797,116 条训练评分**。验证期用于选参，测试期在参数确定后用于最终评价。算法配置、指标和版本见 [迭代三运行与实测](docs/迭代三_运行与实测.md)。

## 快速启动

在项目根目录打开 PowerShell，使用 Python 3.14 创建环境并启动服务。

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-iteration3.txt
.\.venv\Scripts\python.exe -m service.app --port 8769
```

Linux / WSL 可用 `python3 -m venv .venv`，随后用 `.venv/bin/python` 执行安装和启动命令。服务启动后打开 <http://127.0.0.1:8769/graph>。数据 Agent 首页仍可访问 <http://127.0.0.1:8769>。

## 加载数据或复现

- **已有完整提交包**：在解压后的项目目录启动服务，选择清洗任务 `20260923T144724Z-3509cc23`。包内已有完整净表、迭代二模型与画像产物、已校验图谱和六种算法的离线评价。
- **仅克隆 Git 仓库**：需要恢复同一任务的完整净表、正式报告和任务状态，或者用 Hadoop 从仓库内的 MovieLens 1M 原始数据重新清洗。随后按 [迭代三复现步骤](docs/迭代三_运行与实测.md#启动与复现) 训练迭代二模型、构建图谱并登记评价。缺少前置产物时，工作台会提示具体缺项。

## 试用问题

1. 为用户2216推荐8部电影，排除恐怖片。
2. 比较电影 MovieID 1 的社区归属。
3. 对比科幻主题的链接分析，返回前8名。
4. 浏览知识图谱中用户2216的训练评分关系，返回8部电影。

推荐完成后可以接着问“改成前5名，只用 Item-Item CF”。图谱工作台可查看来源、训练截止时间和版本。原数据 Agent 的模型辅助对话仍需配置 Responses API。

## 校验和提交打包

```powershell
.\.venv\Scripts\python.exe scripts/verify_iteration3.py --task-id 20260923T144724Z-3509cc23
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/*.js
.\.venv\Scripts\python.exe scripts/package_iteration3.py --task-id 20260923T144724Z-3509cc23
```

## 前两轮文档

- 迭代一：[Hadoop 清洗与数据质量提交说明](README_提交说明.md)。
- 迭代二：[分类、聚类与降维运行说明](docs/迭代二_系统说明与运行.md)、[实跑结果](docs/迭代二_实跑结果.md)、[演示与验收](docs/迭代二_演示与验收.md)及[分类模型指南](CLASSIFICATION_GUIDE.md)。
