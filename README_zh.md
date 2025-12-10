# EventGraphRAG

[English](README.md) | 简体中文

EventGraphRAG（事件图检索增强生成）是一个基于事件中心知识图谱的 Python 库，用于从文档中构建知识图谱并实现增强的检索生成。

## 特性

- **事件提取**：自动从文本文档中提取事件和实体
- **图谱构建**：构建包含事件节点和关系的知识图谱
- **相似度链接**：使用嵌入向量连接不同chunk中的相似实体
- **事件激活**：基于逆文档频率计算chunk相关性
- **LLM推理**：使用语言模型推断事件关系
- **高效检索**：基于事件图遍历实现高效的chunk检索
- **并行处理**：并发处理提升性能

## 安装

### 使用 uv（推荐）

```bash
# 克隆仓库
git clone https://github.com/yourusername/eventgraphrag.git
cd eventgraphrag

# 使用 uv 安装依赖
uv sync

# 或者以开发模式安装
uv pip install -e .
```

## 配置

1. 复制示例配置文件：
```bash
cp config/config.example.env .env
```

2. 编辑 `.env` 文件，添加你的 OpenAI API key：
```
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1
```

或者设置环境变量：
```bash
export OPENAI_API_KEY=your_api_key_here
export OPENAI_BASE_URL=https://api.openai.com/v1
```

## 快速开始

```python
from eventgraphrag import EventAsIndex
from eventgraphrag.utils.text_utils import split_text_by_tokens_preserve_sentences
from eventgraphrag.utils.llm_utils import embedding
import numpy as np

# 1. 加载并分块文本
text = "你的长文档文本..."
chunks = split_text_by_tokens_preserve_sentences(text, max_tokens=512)

# 2. 构建事件图索引
model = EventAsIndex(chunks)
model.process_all_chunks()
model.compute_similarity_edges(threshold=0.8)
model.activate_event(s=1.5)
model.update_event()
model.event_sentecne_process()

# 3. 准备问题
questions = ["故事中发生了什么？", "谁参与了？"]
question_embeddings = np.array(embedding(questions))

# 4. 检索相关chunks
from eventgraphrag.retrieval import get_target_chunk

for i, question in enumerate(questions):
    target_chunks = get_target_chunk(
        question_em=question_embeddings[i],
        event_sentencelist=model.event_sentencelist,
        event_sentencelist_em=model.event_sentencelist_em,
        event_sentencelistwithid=model.event_sentencelistwithid,
        G_eventsentence=model.G_eventsentence
    )

    # 获取实际的chunk文本
    retrieved_texts = [chunks[idx] for idx in target_chunks]
    print(f"问题: {question}")
    print(f"检索到 {len(retrieved_texts)} 个chunks")
```

## 高级用法

### 自定义配置

```python
from eventgraphrag import EventAsIndex
from eventgraphrag import config

# 修改配置
config.SIMILARITY_THRESHOLD = 0.85
config.MAX_WORKERS = 50
config.TOP_K_CHUNKS = 15

# 使用自定义配置
model = EventAsIndex(chunks)
model.compute_similarity_edges(
    threshold=config.SIMILARITY_THRESHOLD,
    block_size=1000
)
```

### 评估

```python
from eventgraphrag.evaluation import RAGContext, justdoit, rate

# 准备评估上下文
ctx = RAGContext(
    question_emb=question_embeddings,
    questions_raw=questions,
    answers=ground_truth_answers,
    model=model
)

# 获取答案
llm_answers, recall_lists = justdoit(ctx)

# 评估
score = rate(llm_answers, ground_truth_answers, questions)
print(f"平均分数: {score}")
```

## 项目结构

```
EventGraphRAG/
├── eventgraphrag/           # 主包
│   ├── __init__.py
│   ├── config.py           # 配置设置
│   ├── models/             # 核心模型
│   │   ├── event_index.py  # EventAsIndex 类
│   │   └── chunk_processor.py
│   ├── utils/              # 工具函数
│   │   ├── llm_utils.py    # LLM 和嵌入函数
│   │   ├── text_utils.py   # 文本处理
│   │   ├── token_utils.py  # Token 计数
│   │   └── prompts.py      # LLM 提示词
│   ├── retrieval/          # 检索函数
│   │   └── retriever.py
│   └── evaluation/         # 评估工具
│       └── evaluator.py
├── examples/               # 示例脚本
│   ├── basic_usage.py
│   └── full_evaluation.py
├── tests/                  # 单元测试
├── config/                 # 配置文件
│   └── config.example.env
├── pyproject.toml         # 项目配置
├── LICENSE                # 许可证
├── README.md              # 英文文档
└── README_zh.md           # 中文文档
```

## 工作原理

1. **文本分块**：将文档分割成chunks，同时保持句子完整性
2. **实体和事件提取**：LLM从每个chunk中提取实体和事件序列
3. **嵌入**：使用OpenAI的嵌入API对所有实体和事件进行嵌入
4. **相似度图**：基于嵌入相似度链接不同chunks中的相似实体
5. **聚类分析**：识别实体聚类并使用IDF进行加权
6. **Chunk激活**：基于共享实体聚类对chunk对进行评分
7. **事件关系提取**：LLM推断激活chunk对之间的事件关系
8. **事件图**：构建最终的事件图以实现高效检索
9. **查询处理**：问题被嵌入并与事件节点匹配
10. **图遍历**：通过图边检索相关事件
11. **Chunk排序**：对chunks进行排序并返回以生成答案

## API 参考

### EventAsIndex

构建基于事件的索引的主类。

**方法：**
- `process_all_chunks()`：并行处理所有chunks
- `compute_similarity_edges(threshold, block_size)`：计算实体相似度边
- `activate_event(s)`：计算chunk激活分数
- `update_event()`：使用LLM提取事件关系
- `event_sentecne_process()`：处理事件句子子图

### 检索函数

- `get_target_chunk(question_em, ...)`：为问题检索top-K个相关chunks

### 评估函数

- `justdoit(ctx)`：回答上下文中的所有问题
- `rate(answers, ground_truth, questions)`：评估答案质量

## 从原始代码迁移

如果你有原来的 `main.py` 文件，迁移很简单：

### 旧代码（main.py）
```python
# 所有代码都在一个文件中
from openai import OpenAI
client = OpenAI(api_key="xxx", base_url="...")

def llm(sys, context, model="qwen2.5-7b-instruct"):
    # ...
```

### 新代码（使用eventgraphrag包）
```python
# 使用模块化的包结构
from eventgraphrag import EventAsIndex
from eventgraphrag.utils.llm_utils import llm, embedding
from eventgraphrag.utils.text_utils import split_text_by_tokens_preserve_sentences
from eventgraphrag.evaluation import RAGContext, justdoit, rate

# 配置通过环境变量或config.py设置
import os
os.environ["OPENAI_API_KEY"] = "your_key"
os.environ["OPENAI_BASE_URL"] = "your_url"
```

查看 `examples/full_evaluation.py` 获取完整的迁移示例。

## 示例脚本

### 基础用法
```bash
python examples/basic_usage.py
```

### 完整评估（复制原main.py功能）
```bash
python examples/full_evaluation.py
```

## 开发

### 运行测试
```bash
uv run pytest
```

### 代码格式化
```bash
uv run black eventgraphrag/
```

### 类型检查
```bash
uv run mypy eventgraphrag/
```

## 贡献

欢迎贡献！请随时提交 Pull Request。

## 许可证

MIT License

## 引用

如果你在研究中使用此库，请引用：

```bibtex
@software{eventgraphrag2024,
  title={EventGraphRAG: Event-based Graph Retrieval Augmented Generation},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/eventgraphrag}
}
```

## 致谢

本项目使用：
- OpenAI API 用于嵌入和语言模型
- NetworkX 用于图操作
- ModelScope 数据集用于评估

## 联系方式

如有问题或建议，请在 GitHub 上提交 issue 或联�� [your.email@example.com]
