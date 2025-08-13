import numpy as np
import jieba
import json
import re
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
from myembeddings import MyEmbeddings
from langchain.document_loaders import UnstructuredFileLoader, TextLoader
from langchain.text_splitter import CharacterTextSplitter
from typing import List, Tuple, Dict
from langchain.docstore.document import Document
from pypinyin import lazy_pinyin
from tqdm import tqdm
import datetime
from loguru import logger
from transformers import BertModel
from setting import EMBEDDING_DEVICE, USE_MY
# if USE_MY:
#     from my_faiss import FAISS
# else:
from langchain.vectorstores import FAISS
from sklearn.metrics import precision_score, recall_score, f1_score, ndcg_score
import numpy as np

POOLING = 'cls'
BERT = 'text2vec-large-chinese'
# EMBEDDING_DEVICE = "cuda:3" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
VS_ROOT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vector_store")
import sys
sys.setrecursionlimit(100000)

def calculate_mrr_at_10(label_lst, pred_lst):
    mrr = 0.0
    num_queries = len(label_lst)
    
    for i in range(num_queries):
        label = label_lst[i]
        predictions = pred_lst[i]
        for rank, prediction in enumerate(predictions, start=1):
            if prediction in label:
                mrr += 1.0 / rank
                break
    return mrr / num_queries

class SimcseModel(nn.Module):
    """Simcse有监督模型定义"""
    def __init__(self, pretrained_model: str, pooling: str):
        super(SimcseModel, self).__init__()
        # config = BertConfig.from_pretrained(pretrained_model)   # 有监督不需要修改dropout
        self.bert = BertModel.from_pretrained(pretrained_model)
        self.pooling = pooling
        
    def forward(self, input_ids, attention_mask, token_type_ids):
        
        # out = self.bert(input_ids, attention_mask, token_type_ids)
        out = self.bert(input_ids, attention_mask, token_type_ids, output_hidden_states=True)

        if self.pooling == 'cls':
            return out.last_hidden_state[:, 0]  # [batch, 768]
        
        if self.pooling == 'pooler':
            return out.pooler_output            # [batch, 768]
        
        if self.pooling == 'last-avg':
            last = out.last_hidden_state.transpose(1, 2)    # [batch, 768, seqlen]
            return torch.avg_pool1d(last, kernel_size=last.shape[-1]).squeeze(-1)       # [batch, 768]
        
        if self.pooling == 'first-last-avg':
            first = out.hidden_states[1].transpose(1, 2)    # [batch, 768, seqlen]
            last = out.hidden_states[-1].transpose(1, 2)    # [batch, 768, seqlen]                   
            first_avg = torch.avg_pool1d(first, kernel_size=last.shape[-1]).squeeze(-1) # [batch, 768]
            last_avg = torch.avg_pool1d(last, kernel_size=last.shape[-1]).squeeze(-1)   # [batch, 768]
            avg = torch.cat((first_avg.unsqueeze(1), last_avg.unsqueeze(1)), dim=1)     # [batch, 2, 768]
            return torch.avg_pool1d(avg.transpose(1, 2), kernel_size=2).squeeze(-1)     # [batch, 768]

class  ChineseTextSplitter(CharacterTextSplitter):
    def __init__(self, file_name, sentence_size, **kwargs):
        super().__init__(**kwargs)
        self.sentence_size = sentence_size
        self.file_name = file_name

    def split_text(self, text: str) -> List[str]:   ##此处需要进一步优化逻辑
        # pos = text.find("第一条")
        # if pos != -1:
        #     text = text[pos:]
        # text = text.replace("\n","")
        # text = re.sub(r"(第[零一二三四五六七八九十百]+条)", r"\n\1", text)
        ls = [value for key, value in json.loads(text).items()]
        # ls = [self.file_name+i for i in text.split("\n") if i]
        # for ele in ls:
        #     if len(ele) > self.sentence_size:
        #         ele1 = re.sub(r'([,，.]["’”」』]{0,2})([^,，.])', r'\1\n\2', ele)
        #         ele1_ls = ele1.split("\n")
        #         for ele_ele1 in ele1_ls:
        #             if len(ele_ele1) > self.sentence_size:
        #                 ele_ele2 = re.sub(r'([\n]{1,}| {2,}["’”」』]{0,2})([^\s])', r'\1\n\2', ele_ele1)
        #                 ele2_ls = ele_ele2.split("\n")
        #                 for ele_ele2 in ele2_ls:
        #                     if len(ele_ele2) > self.sentence_size:
        #                         ele_ele3 = re.sub('( ["’”」』]{0,2})([^ ])', r'\1\n\2', ele_ele2)
        #                         ele2_id = ele2_ls.index(ele_ele2)
        #                         ele2_ls = ele2_ls[:ele2_id] + [i for i in ele_ele3.split("\n") if i] + ele2_ls[
        #                                                                                                ele2_id + 1:]
        #                 ele_id = ele1_ls.index(ele_ele1)
        #                 ele1_ls = ele1_ls[:ele_id] + [i for i in ele2_ls if i] + ele1_ls[ele_id + 1:]
        #         id = ls.index(ele)
        #         ls = ls[:id] + [i for i in ele1_ls if i] + ls[id + 1:]
        return ls


def load_file(filepath, sentence_size):
    loader = TextLoader(filepath, autodetect_encoding=True)
    file_name = "《"+filepath.split('/')[-1].replace(".txt","")+"》"
    textsplitter = ChineseTextSplitter(file_name=file_name, sentence_size=sentence_size)
    docs = loader.load_and_split(textsplitter)
    # write_check_file(filepath, docs)
    # with open(filepath,"r") as f:
    #     know_dic = json.load(f)
    # docs = [value for key, value in know_dic.items()]
    return docs

def write_check_file(filepath, docs):
    folder_path = os.path.join(os.path.dirname(filepath), "tmp_files")
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    fp = os.path.join(folder_path, 'load_file.txt')
    with open(fp, 'a+', encoding='utf-8') as fout:
        fout.write("filepath=%s,len=%s" % (filepath, len(docs)))
        fout.write('\n')
        for i in docs:
            fout.write(str(i))
            fout.write('\n')
        fout.close()

def init_knowledge_base(filepath, sentence_size):
    loaded_files = []
    failed_files = []
    if isinstance(filepath, str):
        if not os.path.exists(filepath):
            print("路径不存在")
            return None
        elif os.path.isfile(filepath):
            file = os.path.split(filepath)[-1]
            try:
                docs = load_file(filepath, sentence_size)
                logger.info(f"{file} 已成功加载")
                loaded_files.append(filepath)
            except Exception as e:
                logger.error(e)
                logger.info(f"{file} 未能成功加载")
                return None
        elif os.path.isdir(filepath):
            docs = []
            for file in tqdm(os.listdir(filepath), desc="加载文件"):
                fullfilepath = os.path.join(filepath, file)
                try:
                    docs += load_file(fullfilepath, sentence_size)
                    loaded_files.append(fullfilepath)
                except Exception as e:
                    logger.error(e)
                    failed_files.append(file)

            if len(failed_files) > 0:
                logger.info("以下文件未能成功加载：")
                for file in failed_files:
                    logger.info(f"{file}\n")
    return docs

def seperate_list(ls: List[int]) -> List[List[int]]:
    lists = []
    ls1 = [ls[0]]
    for i in range(1, len(ls)):
        if ls[i - 1] + 1 == ls[i]:
            ls1.append(ls[i])
        else:
            lists.append(ls1)
            ls1 = [ls[i]]
    lists.append(ls1)
    return lists


def torch_gc():
    if torch.cuda.is_available():
        # with torch.cuda.device(DEVICE):
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    elif torch.backends.mps.is_available():
        try:
            from torch.mps import empty_cache
            empty_cache()
        except Exception as e:
            print(e)
            print("如果您使用的是 macOS 建议将 pytorch 版本升级至 2.0.0 或更高版本，以支持及时清理 torch 产生的内存占用。")

class LocalDocQA:
    chunk_size: int = 250
    chunk_conent: bool = False
    score_threshold: int = 0

    def init_cfg(self,
                 embedding_model, 
                 ):
        if not USE_MY:
            self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model,model_kwargs={'device': EMBEDDING_DEVICE})
        
        else:
            # model = SimcseModel(pretrained_model=BERT, pooling=POOLING)
            # model.to(EMBEDDING_DEVICE)
            # model.load_state_dict(torch.load(embedding_model))
            self.embeddings = MyEmbeddings(model_name=embedding_model, model_kwargs={'device': EMBEDDING_DEVICE})
        

    def init_knowledge_vector_store(self,docs):
        if len(docs) > 0:
            logger.info("文件加载完毕，正在生成向量库")
            vs_path = os.path.join(VS_ROOT_PATH,
                                           f"""{"".join(lazy_pinyin("tmp_files"))}_FAISS_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}""")
            vector_store = FAISS.from_documents(docs, self.embeddings)  # docs 为Document列表
            torch_gc()
            vector_store.save_local(vs_path)
            vector_store = FAISS.load_local(vs_path, self.embeddings)
            return vector_store
        else:
            logger.info("文件均未成功加载，请检查依赖包或替换为其他文件再次上传。")
            return None

    def get_knowledge_based_answer(self, query, vector_store, topk, query_model):
        vector_store.chunk_size = self.chunk_size
        vector_store.chunk_conent = self.chunk_conent
        vector_store.score_threshold = self.score_threshold
        if query_model:
            embedding = query_model.embed_query(query)
            related_docs_with_score = vector_store.similarity_search_with_score_by_vector(embedding,k=topk)
        else:
            related_docs_with_score = vector_store.similarity_search_with_score(query, k=topk)
        torch_gc()
        return related_docs_with_score


def law_retrival_label(text):
    law_list = re.findall(r'(《.*?》)', text, re.M)
    articles = text.split('》')

    # 条目对不上
    if len(law_list) > 0 and len(articles) != len(law_list) + 1:
        return None

    cnt = 1
    valid_law = {}

    for law_name in law_list:
        law_name = law_name.replace("《","").replace("》","")
        article_list = re.findall(r'(第[\u4e00-\u9fa5]*?条)', articles[cnt], re.M)
        if law_name in valid_law:
            valid_law[law_name].update(article_list)
        else:
            valid_law[law_name] = set(article_list)
        cnt += 1

    return valid_law

# Metric2
def gen_law_metric(preds, labels):

    score_dict = {
        "law_match": 0, #法律名称预测正确的案件比例
        "law_article_match": 0, #法律和法条都预测正确的案件比例
        "punishment_match": 0
    }

    is_law_matchs = []
    is_law_article_matchs = []

    for pred, label in zip(preds, labels):
        label = "《刑法》"+label
        law_preds = {}
        keys = []
        for source in pred:
            valid_law_pred = law_retrival_label(source)
            if len(valid_law_pred)==0:
                continue
            key_temp = list(valid_law_pred.keys())[0]
            values_tmp = list(valid_law_pred.values())[0]
            if key_temp not in keys:
                keys.append(key_temp)
                law_preds[key_temp]=values_tmp
            else:
                law_preds[key_temp].update(values_tmp)
        valid_law_label = law_retrival_label(label)
        if not valid_law_label:
            is_law_matchs.append(0)
            is_law_article_matchs.append(0)
            continue

        if len(law_preds)!=0 and set(valid_law_label.keys()).issubset(set(law_preds.keys())):
            is_law_matchs.append(1)
            law_article_match = True
            for k, v in valid_law_label.items():
                # if top_k==1:
                #     if valid_law_pred[k] != v:
                #         law_article_match = False
                # else:
                if not v.issubset(law_preds[k]):
                    law_article_match = False
                break
            if law_article_match:
                is_law_article_matchs.append(1)
            else:
                is_law_article_matchs.append(0)
        else:
            is_law_matchs.append(0)
            is_law_article_matchs.append(0)

    score_dict['law_match'] = float(np.mean(is_law_matchs))
    score_dict['law_article_match'] = float(np.mean(is_law_article_matchs))

    return score_dict, is_law_matchs, is_law_article_matchs

def jaccard_index(pred_lst, truth_lst):
    intersection = len(set(pred_lst).intersection(set(truth_lst)))
    union = len(set(pred_lst).union(set(truth_lst)))
    return intersection / union if union > 0 else 0

def multiple_jaccard_indexes(list_of_pred_lsts, list_of_truth_lsts):
    total_jaccard = 0
    count = len(list_of_pred_lsts)
    for pred_lst, truth_lst in zip(list_of_pred_lsts, list_of_truth_lsts):
        jaccard = jaccard_index(pred_lst, truth_lst)
        total_jaccard += jaccard
    return total_jaccard / count if count > 0 else 0

def pred_law_metric(preds, labels, top_k, epoch=None):
    score_dict = {}
    corr_index = []
    for i in range(len(top_k)):
        preds_k = preds[i]
        correct_count = 0
        total_count = len(labels)  # 总样本数
        # 遍历每个查询
        index = 0
        for true, predicted in zip(labels, preds_k):
            if isinstance(true,str):
                true = [true]
            if epoch:
                if not set(true).isdisjoint(set(predicted)):
                    correct_count += 1  # 预测正确
                    if top_k[i]==3:
                        corr_index.append(index)                    
            else:
                if set(true).issubset(set(predicted)):  # 如果所有真实标签都在预测结果中
                    correct_count += 1  # 预测正确
                    if top_k[i]==3:
                        corr_index.append(index)
            index+=1
        recall_k = correct_count / total_count
        score_dict["recall@"+str(top_k[i])]=recall_k
        if top_k[i]==10:
            MRR10 = calculate_mrr_at_10(labels, preds_k)
            JACC = multiple_jaccard_indexes(preds_k, labels)
    score_dict["MRR@10"] = MRR10
    score_dict["JACC"] = JACC
    return score_dict, corr_index
