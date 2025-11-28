#%%
import json
from openai import OpenAI
import re
import difflib
import networkx as nx
import numpy as np
import networkx as nx
from collections import defaultdict, deque
import math
from concurrent.futures import ThreadPoolExecutor,as_completed
from typing import List

client = OpenAI(
    api_key="xxx", 
    base_url="https://www.dmxapi.cn/v1", 
)
def llm(sys,context,model="qwen2.5-7b-instruct"):
    response = client.chat.completions.create(  #
                model=model,  # 填写需要调用的模型编码
                messages=[
                    {"role": "system", "content":str(sys)},
                    {"role": "user", "content":str(context)},
                ]).choices[0].message.content
    return response
def count_tokens(texts: List[str]) -> int:
    """计算文本列表的总tokens数（简化估算）"""
    total = 0
    for text in texts:
        # 简化估算：假设每个字符对应0.74 tokens（实际应使用tiktoken）
        total += math.ceil(len(text) * 0.74)
    return total

def split_texts(texts: List[str], max_tokens: int = 8000) -> List[List[str]]:
    """将文本列表拆分为不超过max_tokens的批次"""
    if not texts:
        return [[]]
    
    batches = []
    current_batch = []
    current_tokens = 0
    
    for text in texts:
        text_tokens = math.ceil(len(text) * 0.74)  # 简化估算
        
        # 如果当前批次添加该文本后会超过限制，则新建批次
        if current_tokens + text_tokens > max_tokens:
            if current_batch:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0
        
        current_batch.append(text)
        current_tokens += text_tokens
    
    if current_batch:
        batches.append(current_batch)
    
    return batches

def embedding(context):
    """生成文本的嵌入向量，支持大输入分批处理，空值返回0向量"""
    # 处理空输入
    if not context:
        print("接收到空输入，返回空列表。")
        return []
    
    # 确保输入是列表
    if not isinstance(context, list):
        print(f"输入不是列表，已自动转换为列表，长度为: {len(context)}")
        context = [context]
    
    # 记录原始索引和有效文本
    valid_texts = []
    valid_indices = []
    original_length = len(context)
    
    for idx, item in enumerate(context):
        # 检查是否为有效文本
        text = str(item).strip() if item is not None else ""
        if text:
            valid_texts.append(text)
            valid_indices.append(idx)
    
    # 初始化结果列表为全0向量
    # 假设嵌入向量维度为1536（text-embedding-3-small的默认维度）
    embedding_dim = 1536
    result = [[0.0 for _ in range(embedding_dim)] for _ in range(original_length)]
    
    if not valid_texts:
        return result  # 全部为无效值，返回全0向量列表
    
    # 计算总tokens并分批
    total_tokens = count_tokens(valid_texts)
    all_embeddings = []
    
    if total_tokens <= 8000:

        # 直接处理
        response = client.embeddings.create(
            input=valid_texts,
            model="text-embedding-3-small"
        )
        all_embeddings = [item.embedding for item in response.data]

    else:
        # 分批处理
        batches = split_texts(valid_texts)
        print("\n文本总长度超出单次请求限制，将进行分批处理。")
        print(f"共分成 {len(batches)} 个批次。")
        for i,batch in enumerate(batches):
            print(f"\n正在处理批次 {i+1}/{len(batches)} ")
            response = client.embeddings.create(
                input=batch,
                model="text-embedding-3-small"
            )
            all_embeddings.extend([item.embedding for item in response.data])
    
    # 将有效嵌入向量放回正确位置
    for idx, embedding in zip(valid_indices, all_embeddings):
        result[idx] = embedding
    
    return result
def extract_json(text: str) -> dict:
    """
    从文本中提取JSON对象，支持以下情况：
    1. 纯JSON格式的文本
    2. 被```json和```包裹的JSON代码块
    3. 文本中包含的单个JSON对象
    """
    # 情况1：检查是否为被```json包裹的代码块
    if "```json" in text.lower() and "```" in text:
        # 提取被```json和```包围的内容
        code_block_pattern = r'```json(.*?)```'
        match = re.search(code_block_pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            json_str = match.group(1).strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass  # 继续尝试其他方法
    
    # 情况2：检查是否为普通JSON代码块（被```包裹）
    if "```" in text:
        code_block_pattern = r'```(.*?)```'
        match = re.search(code_block_pattern, text, re.DOTALL)
        if match:
            json_str = match.group(1).strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass  # 继续尝试其他方法
    
    # 情况3：尝试直接解析整个文本
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass  # 继续尝试其他方法
    
    # 情况4：从文本中提取JSON对象
    json_pattern = r'(\{.*?\})'
    match = re.search(json_pattern, text, re.DOTALL)
    if match:
        json_str = match.group(1)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass  # 无法解析提取的内容
    
   
    # 未找到有效JSON
    return None

#%%数据预处理，切chunks

from datasets import load_dataset
import tiktoken
import re

# Login using e.g. `huggingface-cli login` to access this dataset
#ds = load_dataset("ai-hyz/MemoryAgentBench")
from modelscope.msdatasets import MsDataset
ds =  MsDataset.load('AI-ModelScope/MemoryAgentBench')

def extract_questions(text_list):
    """
    从文本列表中提取 'Now Answer the Question:' 后面的纯问题文本
    
    参数：
        text_list (list of str): 文本列表，每个元素是一个包含问题和选项的字符串
    
    返回：
        questions (list of str): 提取出的纯问题文本列表
    """
    questions = []
    pattern = r"Now Answer the Question:\s*(.*?)\n[A-D]\."  # 假设选项都是 A. B. C. D.
    
    for text in text_list:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            question = match.group(1).strip()
            questions.append(question)
        else:
            questions.append(None)  # 如果匹配失败，可返回 None 或空字符串
    
    return questions


def split_text_by_tokens_preserve_sentences(text, max_tokens=512, model="gpt-4o-mini"):
    """
    将文本切分成不超过 max_tokens 的 chunk，并尽量保证句子完整性。

    参数:
        text (str): 需要被切分的原始文本。
        max_tokens (int): 每个 chunk 的最大 token 数量。
        model (str): 用于选择 tiktoken 编码的模型名称。

    返回:
        list: 一个包含所有切分后文本块 (chunk) 的列表。
    """
    if not text:
        return []

    # 使用正则表达式进行句子分割，这是一个简化的分句逻辑
    # 它会在 '.', '?', '!' 后面且跟着换行或大写字母的地方进行分割
    sentence_endings = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
    sentences = sentence_endings.split(text)
    
    # 如果没有找到符合条件的句子结尾，就用换行符分割
    if len(sentences) == 1:
        sentences = text.split('\n')
        
    # 如果仍然只有一个元素，就按段落分割（两个及以上换行符）
    if len(sentences) == 1:
        sentences = re.split(r'\n{2,}', text)
        
    encoding = tiktoken.encoding_for_model(model)
    
    chunks = []
    current_chunk_sentences = []
    current_chunk_token_count = 0

    for sentence in sentences:
        # 计算当前句子的 token 长度
        sentence_tokens = encoding.encode(sentence)
        sentence_token_count = len(sentence_tokens)

        # 如果单个句子就超过了 max_tokens，我们不得不将其单独作为一个 chunk
        if sentence_token_count > max_tokens:
            if current_chunk_sentences:
                # 先保存当前正在构建的 chunk
                chunks.append(" ".join(current_chunk_sentences))
                current_chunk_sentences = []
                current_chunk_token_count = 0
            
            # 将这个超长句子单独加入 chunks
            chunks.append(sentence)
            continue

        # 检查如果将这个句子添加到当前 chunk，是否会超出 token 限制
        if current_chunk_token_count + sentence_token_count <= max_tokens:
            current_chunk_sentences.append(sentence)
            current_chunk_token_count += sentence_token_count
        else:
            # 如果会超出，就先保存当前 chunk
            chunks.append(" ".join(current_chunk_sentences))
            
            # 然后开始一个新的 chunk，并将当前句子加入
            current_chunk_sentences = [sentence]
            current_chunk_token_count = sentence_token_count

    # 添加最后一个未完成的 chunk
    if current_chunk_sentences:
        chunks.append(" ".join(current_chunk_sentences))

    return chunks
#执行实例
#chunks_longmem=split_text_by_tokens_preserve_sentences(ds['Accurate_Retrieval']['context'][-1])

#%%编码，chunks=》eventunits+llmrelationship
prompt_ner_strictoutput_meanful = '''
You are a strict information extraction assistant. Your task is to extract ALL meaningful and valuable entities from the given paragraph and output them in a FIXED JSON format.

## Rules:
1. **Entity Scope & Value Requirement**:
   - Extract entities with clear semantic meaning and practical value (person, place, organization, time, date, event, concept, brand, product, work, etc.).
   - Exclude meaningless/valueless items:
     - Single letters, numbers, or short combinations with no independent semantic (e.g., "i's", "a", "5", "x12").
     - Generic placeholders, typos, or fragmented words with unclear reference.
     - Redundant punctuation combinations or non-entity strings.
   - Ensure no omission of valuable entities (even if they are short, as long as they have clear meaning).
2. **JSON Format Requirements**:
   - The output must be a **single JSON object** (not a list, not plain text).
   - All double quotes (") within string values must be escaped with a backslash (\\"). For example, "The series \\"Charmed\\"" instead of "The series "Charmed"".
   - The only top-level key is **"entity"** (lowercase, exact spelling).
   - The value of "entity" must be a **list of strings** (each entity is a string).
   - Use **double quotes** for all strings and keys (JSON standard, not Python single quotes).
   - No extra text, explanations, or comments (only the JSON object).
3. **Example**:
   - Input: "2024 Paris Olympic official website said @EileenGu will compete on July 28, and some fans mentioned 'i's' by mistake."
   - Output: {"entity": ["2024", "Paris Olympic", "official website", "EileenGu", "July 28", "fans"]}

## Task:
Extract entities from the following paragraph and output strictly according to the above format:
'''
text2eventsentence_prompt = """Extract core event sequences from the provided text. First determine the division of event sequences according to the following rules, then output in the required format:

### I. Rules for Dividing Event Sequences
1. Single event sequence: Determined if 2 or more of the following conditions are met
   - Temporally continuous with no obvious intervals;
   - Logically causal/continuous, where the latter event is a natural development of the former;
   - Core subject (person/object) and occurrence scenario (location/environment) remain unchanged;
   - Centered around the same core goal.

2. Two independent event sequences: Determined if any 1 of the following conditions is met
   - Obvious temporal interruption (e.g., spanning days, intervals of several hours with no connection);
   - No logical causal/continuous relationship, being completely independent actions;
   - Fundamental shift in the core subject or occurrence scenario;
   - Centered around different core goals.

### II. Output Format Requirements
1.  **The output must be a single, valid JSON object.** This object will contain all the extracted event sequences.
2.  **JSON Format Strict Requirement**: All double quotes (") within string values must be escaped with a backslash (\\"). For example, "The series \\"Charmed\\"" instead of "The series "Charmed"".
3. Outer keys are named sequentially as "event1", "event2", ... (sorted by the temporal/logical order of events; consecutive numbering within the same sequence, and sequential numbering for different sequences in the order they appear in the text);
4. Each event includes 3 fields:
   - summary: Core summary within 15 words (no redundant modifications);
   - detailed: Fully restore the key process of the event (without omitting core actions/objects);
   - keyfacts: core facts in the events, presented as an array of strings.

### Example of Correct Output:
{
  "event1": {
    "summary": "Core summary",
    "detailed": "Fully restore the key process of the event without omitting core actions/objects.",
    "keyfacts": [
      "Core fact 1 of the event",
      "Core fact 2 of the event",
      "Core fact 3 of the event",
      ...
    ]
  },
  "event2": {
    "summary": "Core summary",
    "detailed": "Fully restore the key process of the event without omitting core actions/objects.",
    "keyfacts": [
      "Core fact 1 of the event",
      "Core fact 2 of the event"
      ...
    ]
  },
  ...
}
"""
prompt_event_relation_multi= """
You are an event relation analysis expert.  
Your task is analyze the relationship between a single event (Event A) and a list of other atomic events (Event List B), considering their contextual background. Determine whether they are related, including but not limited to: causal relationships, temporal order, conditional relationships, correlations, etc.

Requirements:
1. For each event in Event List B, output the relationship with Event A in JSON format with the following fields:
{
    "eventA": "Content of  event A",
    "eventB": "Content of one event from Event List B",
    "relation_strength": 1-10,   # 1 means almost no relation, 10 means strong relation
    "relation_reason": "Detailed explanation of the reason for the relationship between Event A and Event B, including causal, temporal, conditional, or other connections",
    "relation_summary": "A brief description of the relationship, used as an edge label in a knowledge graph"
}
2. Provide a separate JSON object for each event in Event List B.
3. Even if Event A and an Event B have a very weak relationship, a relation_strength (minimum 1) must be given.
4. Keep the event text and context in their original format.
5. Do not output anything other than JSON.

Example:
EventA: Zhang San wrote a report in the office  
EventListB: [
    "Li Si received an email from Zhang San",
    "Zhang San went to lunch"
]  
Context: Zhang San is responsible for the project report, and Li Si is the project manager  

Output:
[
    {
        "eventA": "Zhang San wrote a report in the office",
        "eventB": "Li Si received an email from Zhang San",
        "relation_strength": 8,
        "relation_reason": "EventA is a prerequisite for EventB. After Zhang San completed the report, the email was sent, so Li Si receiving the email is directly caused by EventA",
        "relation_summary": "causes"
    },
    {
        "eventA": "Zhang San wrote a report in the office",
        "eventB": "Zhang San went to lunch",
        "relation_strength": 3,
        "relation_reason": "EventA and EventB occur in the same general time frame but are not causally related. Writing the report does not directly lead to going to lunch",
        "relation_summary": "temporal co-occurrence"
    }
]
"""

def flatten_list(nested_list):
    result = []
    for item in nested_list:
        if isinstance(item, list):
            result.extend(flatten_list(item))  # 递归展开
        else:
            result.append(item)
    return result
def text2node(text):
    nodelist=extract_json(llm(prompt_ner_strictoutput_meanful,text))
    nodelist=list(set(nodelist['entity']))
    nodelist=flatten_list(nodelist)
    return nodelist
def text2eventsentence(text):
    output=extract_json(llm(text2eventsentence_prompt,text))
    return output
def get_event_names(G, chunk_ids=None, node_type='event'):
    """
    获取指定 chunk 和类型的事件节点名字列表。

    参数：
        chunk_ids (int 或 List[int] 或 None): 指定要获取的 chunk ID(s)，
            如果为 None，则获取所有 chunk。
        node_type (str): 节点类型，默认 'event'

    返回:
        List[str]: 对应事件节点的名字列表
    """
    if chunk_ids is None:
        # 获取所有节点
        return [
            attr.get('name')
            for n, attr in G.nodes(data=True)
            if attr.get('type') == node_type
        ]
    else:
        # 如果是单个 int，转换为列表
        if isinstance(chunk_ids, int):
            chunk_ids = [chunk_ids]

        return [
            attr.get('name')
            for n, attr in G.nodes(data=True)
            if attr.get('chunkid') in chunk_ids and attr.get('type') == node_type
        ]
def getidbyname_eventsentence(G,name):
    for x,arr in G.nodes(data=True):
        if arr.get('type')=='event_sentence'and arr.get('name')==name:
            return x


# ====== 单个 chunk 的独立处理函数 ======
def process_chunk(text, chunkid):
    try:

        nodelist=text2node(text)
        event_sentence=text2eventsentence(text)
        nodelist_e = np.array(embedding(nodelist))

        G = nx.Graph()
        nodeid2name = {}

        # 添加元素节点
        new_node_ids = []
        for i, node in enumerate(nodelist):
            node_id = f"node_{chunkid}_{i}"
            G.add_node(node_id, type='element', chunkid=chunkid,name=node)
            nodeid2name[node_id] = node
            new_node_ids.append(node_id)
        
        #添加事件序列节点
       
        for n, x in enumerate(event_sentence.values()):
            node_id = f"event_sentence_{chunkid}_{n}"
            G.add_node(node_id, type='event_sentence', chunkid=chunkid, name=x['summary'], keyfacts=x['keyfacts'])
            nodeid2name[node_id] = x['summary']
        
        print(f"✅ Chunk {chunkid} 处理完成：{len(G.nodes)} 个节点")
        return [{
            "G": G,
            "nodeid2name": nodeid2name,
            "nodelistid": new_node_ids,
            "nodelist_embedding": nodelist_e,
        },chunkid]
    except Exception as e:
        print(f"❌ Chunk {chunkid} 处理失败: {e}")
        return ['error',chunkid]

# ====== 主类 ======
class EventAsIndex:
    def __init__(self,chunks):
        self.G = nx.Graph()
        self.nodeid2name = {}
        self.nodelistid = []
        self.nodelist_embedding = []
        self.matches_node = []
        self.chunks_to_process = []
        self.G_eventsentence = None
        self.event_sentencelistwithid=[]
        self.event_sentencelist_em=[]
        self.event_sentencelist=[]
        self.chunks=chunks
        self.errolist=[]

    def process_all_chunks(self):
        """
        并行处理所有 chunks（不计算相似度）
        """
        # 初始处理所有非空文本
        textswithid = [(x, y) for x, y in enumerate(self.chunks) if y]  # 过滤空文本
        results = []
        with ThreadPoolExecutor(max_workers=100) as executor:
            futures = [executor.submit(process_chunk, text, chunkid) for chunkid, text in textswithid]
            for future in as_completed(futures):
                results.append(future.result())

        # 提取初始错误列表
        errolist = []
        for r, chunk_id in results:
            if r == 'error':
                errolist.append(chunk_id)
            else:
                self.G = nx.compose(self.G, r["G"])
                self.nodeid2name.update(r["nodeid2name"])
                self.nodelistid.extend(r["nodelistid"])
                if len(self.nodelist_embedding) == 0:
                    self.nodelist_embedding = r["nodelist_embedding"]
                else:
                    self.nodelist_embedding = np.vstack([self.nodelist_embedding, r["nodelist_embedding"]])

        # 最多重试3次处理错误列表
        max_retries = 3
        retry_count = 0
        while errolist and retry_count < max_retries:
            retry_count += 1
            print(f"🔄 第 {retry_count} 次重试处理错误数据，共 {len(errolist)} 条")
            
            # 从原始文本中筛选出需要重试的chunk（根据id匹配）
            retry_texts = [(chunk_id, self.chunks[chunk_id]) for chunk_id in errolist]
            
            # 并行处理重试数据
            retry_results = []
            with ThreadPoolExecutor(max_workers=100) as executor:
                futures = [executor.submit(process_chunk, text, chunkid) for chunkid, text in retry_texts]
                for future in as_completed(futures):
                    retry_results.append(future.result())
            
            # 处理重试结果，更新错误列表和全局数据
            new_errolist = []
            for r, chunk_id in retry_results:
                if r == 'error':
                    new_errolist.append(chunk_id)
                else:
                    self.G = nx.compose(self.G, r["G"])
                    self.nodeid2name.update(r["nodeid2name"])
                    self.nodelistid.extend(r["nodelistid"])
                    self.nodelist_embedding = np.vstack([self.nodelist_embedding, r["nodelist_embedding"]])
            
            # 更新错误列表（未处理成功的将进入下一次重试）
            errolist = new_errolist

        if errolist:
            print(f"⚠️ 达到最大重试次数（{max_retries}次），仍有 {len(errolist)} 条数据处理失败")
            self.errolist = errolist
        else:
            print(f"✅ 所有数据处理完成（包括重试）")

        print(f"最终节点总数：{len(self.G.nodes)} 个")
    def retry_once(self):
        """
        对错误列表中的数据进行一次重试处理
        """
        if not self.errolist:
            print("⚠️ 当前没有错误数据需要重试")
            return

        print(f"🔄 对错误列表中的 {len(self.errolist)} 条数据进行一次重试处理")
        
        # 从原始文本中筛选出需要重试的chunk（根据id匹配）
        retry_texts = [(chunk_id, self.chunks[chunk_id]) for chunk_id in self.errolist]
        
        # 并行处理重试数据
        retry_results = []
        with ThreadPoolExecutor(max_workers=100) as executor:
            futures = [executor.submit(process_chunk, text, chunkid) for chunkid, text in retry_texts]
            for future in as_completed(futures):
                retry_results.append(future.result())
        
        # 处理重试结果，更新错误列表和全局数据
        new_errolist = []
        for r, chunk_id in retry_results:
            if r == 'error':
                new_errolist.append(chunk_id)
            else:
                self.G = nx.compose(self.G, r["G"])
                self.nodeid2name.update(r["nodeid2name"])
                self.nodelistid.extend(r["nodelistid"])
                self.nodelist_embedding = np.vstack([self.nodelist_embedding, r["nodelist_embedding"]])
        
        # 更新错误列表（未处理成功的将保留）
        self.errolist = new_errolist

        if self.errolist:
            print(f"⚠️ 重试后仍有 {len(self.errolist)} 条数据处理失败")
        else:
            print(f"✅ 重试处理完成，所有数据均已成功处理")
    def compute_similarity_edges(self, threshold=0.8, block_size=1000):
        """分块计算：将节点分成小块，带中间过程打印"""
        emb = np.array(self.nodelist_embedding)
        n = len(emb)
        self.matches_node = []
        
        # 计算总块数（向上取整）
        total_blocks = (n + block_size - 1) // block_size
        print(f"🚀 开始分块计算节点相似度，共 {n} 个节点，分 {total_blocks} 块，每块 {block_size} 个节点，阈值 {threshold}")
        
        for block_idx in range(total_blocks):
            # 计算当前块的起始和结束索引
            start = block_idx * block_size
            end = min((block_idx + 1) * block_size, n)
            current_block_size = end - start  # 最后一块可能小于block_size
            
            if current_block_size <= 0:
                continue  # 避免无效块
            
            print(f"\n🔍 处理块 {block_idx + 1}/{total_blocks}：节点范围 [{start}, {end-1}]，共 {current_block_size} 个节点")
            
            # 当前块的embedding（start到end）
            block_emb = emb[start:end]
            
            # 计算当前块与所有节点的相似度（shape: [current_block_size, n]）
            print(f"  正在计算当前块与所有节点的相似度...")
            sim_block = np.dot(block_emb, emb.T)
            
            # 对角线置0（排除节点与自身的相似度）
            # 自身节点在当前块中的索引：global_i = start + r，对应的global_j = start + r
            # 因此在sim_block中，行r对应的列范围是[start, end)，需要将对角线（r, r + start - start）=（r, r）置0
            np.fill_diagonal(sim_block, 0)
            print(f"  相似度矩阵计算完成，形状 {sim_block.shape}，已排除自身相似度")
            
            # 筛选条件：相似度>threshold 且 目标节点索引>当前节点索引（避免重复边，只保留i<j的边）
            # 当前块中节点的全局索引是 [start, end)，对应的行索引是 [0, current_block_size)
            # 对于行r（对应全局索引i=start+r），有效的j必须 > i
            mask = (sim_block > threshold) & (np.arange(n) > np.arange(start, end)[:, np.newaxis])
            rows, cols = np.where(mask)
            
            # 转换为全局索引并记录边
            block_edges = []
            for r, c in zip(rows, cols):
                global_i = start + r  # 块内行索引r对应的全局节点索引
                global_j = c          # 列索引直接对应全局节点索引
                if global_i < global_j:  # 再次确认避免重复（保险措施）
                    a = self.nodelistid[global_i]
                    b = self.nodelistid[global_j]
                    s = sim_block[r, c]
                    block_edges.append((a, b, float(s)))
            
            # 添加到总结果
            self.matches_node.extend(block_edges)
            for a, b, s in block_edges:
                self.G.add_edge(a, b, relationship='same_as', type='node_node_simi', score=s)
            
            print(f"  块 {block_idx + 1} 处理完成，生成 {len(block_edges)} 条有效边，累计边数：{len(self.matches_node)}")
        
        print(f"\n✅ 所有块处理完成！总生成相似节点边：{len(self.matches_node)} 条")


    def activate_event(self,s):
        #基于逆文档频率作为权重，然后计算chunks之间的激活值

        # 示例相似度列表（节点ID+相似度）
        similar_pairs = self.matches_node
        # 从节点ID提取所属chunk（x）
        def get_chunk_id(node_id):
            match = re.match(r'node_(\d+)_\d+', node_id)
            return int(match.group(1)) if match else None

        # 步骤1：构建节点集群（基于相似度对的连通分量）
        def build_node_clusters(similar_pairs):
            # 构建节点关联图（节点ID之间的连接）
            graph = defaultdict(list)
            all_nodes = set()
            for a, b, _ in similar_pairs:
                graph[a].append(b)
                graph[b].append(a)
                all_nodes.add(a)
                all_nodes.add(b)
            
            # 找连通分量（每个分量为一个集群）
            visited = set()
            clusters = []
            for node in all_nodes:
                if node not in visited:
                    queue = deque([node])
                    visited.add(node)
                    cluster = [node]
                    while queue:
                        current = queue.popleft()
                        for neighbor in graph[current]:
                            if neighbor not in visited:
                                visited.add(neighbor)
                                cluster.append(neighbor)
                                queue.append(neighbor)
                    clusters.append(cluster)
            
            # 为每个集群选核心节点（例如第一个节点）
            cluster_dict = {cluster[0]: cluster for cluster in clusters}  # {核心节点ID: 集群内所有节点ID}
            return cluster_dict

        # 生成节点集群
        node_clusters = build_node_clusters(similar_pairs)
        print(f"集合生成完毕：共{len(node_clusters)} 个集群")

        # 步骤2（改进）：计算集群的IDF权重并归一化
        def compute_cluster_idf_weight(node_clusters, normalize_idf=True):
            # 1. 收集所有集群涉及的chunk，统计总chunk数和集群DF
            all_chunks = set()
            cluster_df = defaultdict(set)  # {核心节点ID: {chunk1, chunk2, ...}}
            
            for core, nodes in node_clusters.items():
                for node in nodes:
                    chunk = get_chunk_id(node)
                    if chunk:
                        cluster_df[core].add(chunk)
                        all_chunks.add(chunk)
            
            total_chunks = len(all_chunks)
            if total_chunks == 0:
                return {}, 0
            
            # 2. 计算原始IDF权重
            raw_idf = {}
            for core, chunks in cluster_df.items():
                df = len(chunks)
                raw_idf[core] = math.log(total_chunks / (df + 1e-6))  # 原始IDF
            
            # 3. 对IDF权重进行归一化（映射到0-1）
            if normalize_idf and raw_idf:
                max_idf = max(raw_idf.values())
                min_idf = min(raw_idf.values())
                if max_idf == min_idf:
                    # 所有集群IDF相同，归一化为0.5（或0）
                    normalized_idf = {core: 0.5 for core in raw_idf}
                else:
                    normalized_idf = {
                        core: (idf_val - min_idf) / (max_idf - min_idf)
                        for core, idf_val in raw_idf.items()
                    }
                return normalized_idf, total_chunks
            else:
                return raw_idf, total_chunks
        # 计算集群权重
        cluster_weight, total_chunks = compute_cluster_idf_weight(node_clusters)
        print(f"\n步骤2：集群IDF权重（总chunk数={total_chunks}）：")

                # 步骤3：计算chunk对的激活值
        def compute_chunk_pair_activation(node_clusters, cluster_weight):
            # 1. 建立“集群核心 → 包含的chunk”映射（方便快速查询）
            cluster_to_chunks = {
                core: set(get_chunk_id(node) for node in nodes if get_chunk_id(node) is not None)
                for core, nodes in node_clusters.items()
            }
            
            # 2. 收集所有涉及的chunk，生成所有可能的chunk对（c1 < c2，避免重复）
            all_chunks = set()
            for chunks in cluster_to_chunks.values():
                all_chunks.update(chunks)
            all_chunks = sorted(all_chunks)
            chunk_pairs = [(c1, c2) for i, c1 in enumerate(all_chunks) for c2 in all_chunks[i+1:]]
            
            # 3. 计算每个chunk对的激活值（共享集群的权重之和）
            chunk_activation = {}
            for c1, c2 in chunk_pairs:
                shared_clusters = []
                for core, chunks in cluster_to_chunks.items():
                    # 若集群同时包含c1和c2，则为共享集群
                    if c1 in chunks and c2 in chunks:
                        shared_clusters.append(core)
                # 激活值 = 共享集群的权重之和
                activation = sum(cluster_weight[core] for core in shared_clusters)
                chunk_activation[(c1, c2)] = activation
            
            return chunk_activation

        # 计算chunk对的激活值
        chunk_activation = compute_chunk_pair_activation(node_clusters, cluster_weight)

        filtered = {(c1, c2): val for (c1, c2), val in chunk_activation.items() if val > s}
        chunk_pairs_list = list(filtered.keys())

        self.chunks_to_process = chunk_pairs_list

        print(len(chunk_pairs_list))

    def update_event(self):
        """
        更新事件关系，针对所有已知 chunk IDs 的事件进行操作。
        """
        with ThreadPoolExecutor(max_workers=100) as outer_executor:
            futures = [
                outer_executor.submit(self.update_event_one, chunk_pair)
                for chunk_pair in self.chunks_to_process
            ]

    
    def update_event_one(self, chunks_to_process):

        new_events_filtered = get_event_names(self.G, chunks_to_process[1],node_type='event_sentence')
        old_events_filtered = get_event_names(self.G, chunks_to_process[0],node_type='event_sentence')

        # 定义处理单个 eventa 的函数
        def process_eventa(eventa):
            """
            针对单个 eventa 与整个 oldevent 列表进行关系抽取
            """
            try:
                # 构建上下文字符串
                context_dict = {
                    "EventA": eventa,
                    "EventListB": old_events_filtered,
                    "Context": f"{self.chunks[chunks_to_process[1]], self.chunks[chunks_to_process[0]]}"
                }

                # 调用 LLM，使用批量 prompt
                output_list = extract_json(llm(prompt_event_relation_multi, context_dict))

                # 筛选强关系
                strong_relations = [
                    (out['eventA'], out['eventB'], out)
                    for out in output_list
                    if out.get('relation_strength', 0) >= 5
                ]
                return strong_relations

            except Exception as e:
                print(f"处理 eventa={eventa} 时出错: {e}")
                return []

        # 并行处理多个 eventa
        all_strong_relations = []
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(process_eventa, eventa) for eventa in new_events_filtered]
            for future in as_completed(futures):
                result = future.result()
                if result:
                    all_strong_relations.extend(result)

        print(f"Total strong relations found: {len(all_strong_relations)}")


        # 更新图结构
        for eventa, eventb, output in all_strong_relations:

            event1=getidbyname_eventsentence(self.G,output['eventA'])
            event2=getidbyname_eventsentence(self.G,output['eventB'])

            self.G.add_edge(
                event1,
                event2,
                relationship=output['relation_summary'],
                strength=output['relation_strength'],
                type='event_event_llm'
            )

    def event_sentecne_process(self):
        event_sentencenodes = [n for n, attr in self.G.nodes(data=True) if attr.get('type') == 'event_sentence']
        G_eventsentence = self.G.subgraph(event_sentencenodes)
        G_eventsentence=G_eventsentence.copy()
        print(f"原始节点数: {G_eventsentence.number_of_nodes()}，原始边数: {G_eventsentence.number_of_edges()}")

        event_sentencelistwithid=[]
        event_sentencelist=[]
        for n, attr in G_eventsentence.nodes(data=True):
            event_sentencelistwithid.append({'name':attr.get('name','unnamed'),'id':n})
            sum=[attr.get('name')]
            sum.extend(attr.get('keyfacts'))
            event_sentencelist.append(str(sum))
        event_sentencelist_em = np.array(embedding(event_sentencelist))
        self.G_eventsentence = G_eventsentence
        self.event_sentencelistwithid=event_sentencelistwithid
        self.event_sentencelist_em=event_sentencelist_em    
        self.event_sentencelist=event_sentencelist

#执行示例
# chunks=chunks_longmem
# model= EventAsIndex(chunks)
# model.process_all_chunks()
# model.compute_similarity_edges()
# model.activate_event(s=1)
# model.update_event()
# model.event_sentecne_process()

#%%检索
def get_sco(node_id,event_sentencelistwithid):
    for i in event_sentencelistwithid:
        if i['id']==node_id:
            return i['score']



def get_neighbors_with_edges(G, node):
    """获取节点的邻居及对应的边属性"""
    neighbors_with_edges = []
    # G.edges(node, data=True) 返回 (node, 邻居, 边属性字典)
    for u, v, attrs in G.edges(node, data=True):
        neighbors_with_edges.append({
            "neighbor": v,  # 邻居节点  
            "edge_attrs": attrs  # 所有边属性（如weight等）
        })
    return neighbors_with_edges

def get_neighers_incluedstrength(G,node_id,event_sentencelistwithid):
    """
    返回给定节点的所有相邻节点列表。
    
    参数:
        G (nx.Graph): networkx 图对象
        node_id (str): 目标节点 ID
    
    返回:
        list: 与 node_id 相连的所有节点 ID
    """
    neighbors = get_neighbors_with_edges(G,node_id)

    neighborslist = [(i['neighbor'], get_sco(i['neighbor'],event_sentencelistwithid),i['edge_attrs']['strength']) for i in neighbors]
    neighborslist=[(item[0],item[1]*item[2]*0.1) for item in neighborslist]

    neighborslist=sorted(neighborslist,key=lambda x:x[1],reverse=True)
    return neighborslist

def topK_unique_chunks(event_list, K=10):
    """
    输入：
        event_list: [(event_sentence_id, score), ...]
        K: 去重后的 top K chunk 数量
    返回：
        top_chunks: 去重后的 chunk_id 列表，按 score 从高到低排序
    """

    top_chunks = []
    seen_chunks = set()

    for event_id, score in event_list:
        chunk_id = int(event_id.split('_')[2])  # 从 'event_sentence_13_3' 提取 13
        if chunk_id not in seen_chunks:
            top_chunks.append(chunk_id)
            seen_chunks.add(chunk_id)
        if len(top_chunks) >= K:
            break

    return top_chunks

def get_target_chunk(question_em,event_sentencelist_em,event_sentencelistwithid,event_sentencelist,G_eventsentence):
    import copy
    deep_copied_list = copy.deepcopy(event_sentencelistwithid)

    sco = np.dot(question_em, event_sentencelist_em.T)
    for i in range(len(event_sentencelist)):
        event_sentencelistwithid[i]['score']=sco[i]
    
    for e in event_sentencelistwithid:
        e['chunkid']=int(e['id'].split('_')[2])

    top3_indices = np.argpartition(sco, -3)[-3:]
    
    target=[]
    for i in top3_indices:
        target.extend([(event_sentencelistwithid[i]['id'],event_sentencelistwithid[i]['score'])])
        neighbers=get_neighers_incluedstrength(G_eventsentence,event_sentencelistwithid[i]['id'],event_sentencelistwithid)
        target.extend(neighbers)

        target=list(set(target))
        target=sorted(target,key=lambda x:x[1],reverse=True)
    #print(target)
    targetchunklist=topK_unique_chunks(target,K=10)

    event_sentencelistwithid=sorted(event_sentencelistwithid,key=lambda x:x['score'],reverse=True)
    if len(targetchunklist)<10:
        for i in event_sentencelistwithid:
            if i['chunkid'] not in targetchunklist:
                targetchunklist.append(i['chunkid'])
            if len(targetchunklist)>=10:
                break
    #print(targetchunklist)
    return targetchunklist

#%%问题回答
answerprompt = '''
You will receive two inputs: 'documents' and 'a question'.
Your task is to answer the given question based only on the provided documents.

Instructions:
1. Carefully read the documents before answering.
2. Think step by step to reach the conclusion (chain of thought).
3. Output in JSON format:
   - "answer": only the final concise answer (no extra words).
   - "reason": your reasoning process (chain of thought), showing how the documents led to the answer.

Format:
{
  "answer": "final short answer only",
  "reason": "step-by-step reasoning based on documents"
}
'''

#并行
def justdoit(ctx):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def process_item(i):
        """处理单个索引的任务函数，返回(索引, llm答案, recall列表)"""
        
        # eventgraph方法
        try:
            model=ctx.model
            chunks=model.chunks
            targetchunklist=get_target_chunk(event_sentencelist=model.event_sentencelist,event_sentencelist_em=model.event_sentencelist_em,event_sentencelistwithid=model.event_sentencelistwithid,G_eventsentence=model.G_eventsentence,question_em=ctx.question_emb[i])
            
            evidencechunk=[]
            #简易版
            for ii in targetchunklist:
                evidencechunk.append(chunks[ii])
            
            llm_answer =(extract_json(llm(answerprompt, 
                    f'Documents:{evidencechunk},Question:{questionlist[i]}', 
                    model='gpt-4o-mini'))['answer'])

            
            recall=targetchunklist
            #print('done')
            return (i, llm_answer, recall) 

        except Exception as e:
            print(f"处理时出错: {e}")
            return (i, 'error', []) 


    # 初始化结果列表
    llmanswerlist = []
    recalllist = []

    # 并行执行（根据LLM接口并发限制调整max_workers）
    max_workers = 100  # 例如：同时运行5个任务，避免触发接口限流
    total = len(ctx.questions_raw)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        futures = {executor.submit(process_item, i): i for i in range(total)}
        
        # 按完成顺序获取结果
        results = []
        for future in as_completed(futures):
            results.append(future.result())

    # 按原始索引排序（保证与questionlist顺序一致）
    results.sort(key=lambda x: x[0])

    # 拆分结果到两个列表
    llmanswerlist = [res[1] for res in results]
    recalllist = [res[2] for res in results]
    return llmanswerlist, recalllist

#%%并行评分
judgeprompt = '''
You are an impartial judge. You will be provided with a User Question, a Right Answer and a Bot Response.
The evaluation should focus on whether the Bot Response aligns with the Right Answer.

then you must rate Bot Response on either 0 or 1:
- 1 means the Bot Response is correct (it aligns with the Right Answer).
- 0 means the Bot Response is incorrect (it does not align with the Right Answer).

Strictly follow this JSON format:

{"rating": 0 or 1}
'''
def rate(llmanswerlist,answers):    
    
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def process_item(i):
        """处理单个元素的函数（供并行调用）"""
        try:
            if llmanswerlist[i]=='error':
                return 'erro'
            else:
                # 构建输入字符串
                a = f"question:{questionlist[i]}\n Right answer:{answers[i]}\n Bot Response:{llmanswerlist[i]}\n"
                # 调用LLM评分
                result = extract_json(llm(judgeprompt, a))['rating']
                return result
        except Exception as e:
            print(f"处理第 {i} 个元素时出错: {e}")
            return None  # 或返回默认值（如-1）

    # 并行执行
    score = []
    # 控制最大并行数（根据LLM接口并发限制调整，避免触发限流）
    max_workers = 100  # 可根据实际情况修改（如10、20）

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        futures = {executor.submit(process_item, i): i for i in range(len(questionlist))}
        
        # 按完成顺序获取结果
        for future in as_completed(futures):
            i = futures[future]
            try:
                res = future.result()
                score.append((i, res))  # 保留原始索引，用于后续排序
            except Exception as e:
                print(f"获取第 {i} 个结果时出错: {e}")
                score.append((i, None))

    # 按原始顺序排序（确保score与questionlist顺序一致）
    score.sort(key=lambda x: x[0])
    score = [item[1] for item in score if item[1]!='erro']  # 提取评分结果

    return  sum(score)/len(score)

#%%执行

#原始文本切分
text=ds['Accurate_Retrieval']['context'][0]
chunks=split_text_by_tokens_preserve_sentences(text, max_tokens=512, model="gpt-4o-mini")

#编码(eventunits+llmrelationship),s为激活强度，s越大交给llm关系判断的chunks越少
model= EventAsIndex(chunks)
model.process_all_chunks()
model.compute_similarity_edges()
model.activate_event(s=1.5)
model.update_event()
model.event_sentecne_process()

#问题准备
questionlist=ds['Accurate_Retrieval']['questions'][0]
questionlist_em=np.array(embedding(questionlist))
questionraw=questionlist
#答案准备
answers=ds['Accurate_Retrieval']['answers'][0]

#问题回答所需的内容准备
model=model
class RAGContext:
    def __init__(self, question_emb, questions_raw,answers,model):
        self.question_emb = question_emb
        self.questions_raw = questions_raw
        self.answers=answers
        self.model=model
ctx= RAGContext(questionlist_em,questionraw,answers,model)

#十次回答+评分求平均
rate_10=[]
for i in range(10):

    llmanswerlist, recalllist=justdoit(ctx) #问题回答
    sumscore=rate(llmanswerlist,answers) #评分
    rate_10.append(sumscore)

    print(f'第{i}次得分: {sumscore}')
sum(rate_10)/len(rate_10)