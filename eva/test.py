# -*- encoding: utf-8 -*-

import random
from threading import local
import time
import token
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
from typing import List
from transformers import WEIGHTS_NAME, CONFIG_NAME
from sentence_transformers import SentenceTransformer
import os
import jsonlines
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import BertConfig, BertModel, BertTokenizer, AutoTokenizer, AutoModel 
from topk_eva import init_knowledge_base, LocalDocQA, pred_law_metric
import json
import pandas as pd
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from setting import EMBEDDING_DEVICE, USE_MY

# os.environ['MASTER_ADDR'] = 'localhost'
# os.environ['MASTER_PORT'] = '8889'
# os.environ['WORLD_SIZE'] = '1'
# # Set a unique rank for each process
# local_rank = int(os.environ.get('RANK', '5'))  # Default rank is 0, ensure each process has a unique rank

# # Initialize the distributed process group
# dist.init_process_group(backend="nccl", init_method="env://", rank = local_rank, world_size=int(os.environ['WORLD_SIZE']))

# # local_rank += 4
# torch.cuda.set_device(local_rank)

DEVICE = torch.device("cuda:5")
random.seed(2023)

# 基本参数
EPOCHS = 10
BATCH_SIZE = 4
LR = 1e-6
MAXLEN = 512
POOLING = 'cls'   # choose in ['cls', 'pooler', 'last-avg', 'first-last-avg']
# DEVICE = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu') 

# 预训练模型目录
model_path = "pretrained_model/BGE-m3"
# 数据位置
ORIGIN_TEST = 'art_diff_test.json'

filepath="data_handler/法条编号-法条内容.json"

docs = init_knowledge_base(filepath=filepath, sentence_size=1000)

def topk_evaluate(path, embedding_model, share, top_k, eva_ratio=1.0):
    querys, labels = [], []
    docs_lsts, similarity_lsts = [[] for i in range(len(top_k))], [[] for i in range(len(top_k))]
    with open(path, 'r') as file:
        for line in file:
            if line.strip():  # 忽略空行
                data = json.loads(line)
                if data['query']:
                    querys.append(data['query'])
                    labels.append(data['law_articles'][0])
                else:
                    continue
    if not share:
        query_model = embedding_model
        query_embedding_model = HuggingFaceEmbeddings(model_name=query_model,model_kwargs={'device': EMBEDDING_DEVICE})
        embedding_model = embedding_model.replace("_query","")
    else:
        query_embedding_model = None
    local_doc_qa = LocalDocQA()
    local_doc_qa.init_cfg(embedding_model)
    vector_store = local_doc_qa.init_knowledge_vector_store(docs)
    # local_doc_qa.get_knowledge_based_answer(querys, vector_store)
    eva_length=int(len(labels)*eva_ratio)
    for i in tqdm(range(eva_length)):
        for j in range(len(top_k)):
            related_docs_with_score = local_doc_qa.get_knowledge_based_answer(querys[i], vector_store,top_k[j], query_model = query_embedding_model)
            docs_lst = [related_docs_with_score[i][0].page_content for i in range(top_k[j])]
            similarity_lst = [related_docs_with_score[i][1] for i in range(top_k[j])]
            docs_lsts[j].append(docs_lst)
            similarity_lsts[j].append(similarity_lst)

    score_dict = pred_law_metric(docs_lsts, labels[:eva_length], top_k)
    print(score_dict)
    return score_dict, docs_lsts, similarity_lsts
        

def test(top_k, path=None, share = True, write_path = None):
    output_dir = path
    score_dict, doc_lsts, similarity_lsts = topk_evaluate(ORIGIN_TEST, output_dir, share=share, top_k=top_k, eva_ratio=1.0)
    results = []
    with open(ORIGIN_TEST, 'r') as file:
        i = 0
        for line in file.readlines():
            line = json.loads(line)
            results.append({"query":line['query'],"law_articles":line['law_articles'],"retrieval":doc_lsts[0][i]})
            i+=1

    with open(write_path, "w") as f:
        for dic in results:
            json.dump(dic,f,ensure_ascii=False)
            f.write("\n")
    
if __name__ == '__main__':
    start_time = time.time()
    test(top_k=[1,5,10,100], 
         path=model_path, 
         share=True, 
         write_path="result_test.json")
    end_time = time.time()
    print(f"运行时间：{end_time - start_time:.2f} 秒")          