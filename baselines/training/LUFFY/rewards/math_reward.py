"""
This module contains the RewardMathFn class, which evaluates mathematical answers
and assigns rewards based on their correctness. It utilizes a language model to 
validate answers when necessary.
"""
from typing import List, Union
import torch
import logging
from deepscaler.globals import THOUGHT_DELIMITER_START, THOUGHT_DELIMITER_END, OAI_RM_MODEL
from deepscaler.rewards import RewardConfig, RewardFn, RewardInput, RewardOutput, RewardType
from deepscaler.rewards.math_utils.utils import extract_answer, grade_answer_sympy, grade_answer_mathd
from deepscaler.system_prompts import ORM_PROMPT
from deepscaler.utils import call_gemini_llm, call_oai_rm_llm, process_llm_output, format_reward, cooccurrence_reward
from deepscaler.rewards.mi_reward import MIRewardRetrievalFn
from deepscaler.rewards.topk_eva import init_knowledge_base, LocalDocQA


ORM_USER_TEMPLATE = """
Problem: {problem}
Answer 1: {answer_1}
Answer 2: {answer_2}
"""
class FAISS_Retriever:
    def __init__(self, embedding_model_path, law_database_docs, device="cuda"):
        """
        初始化 LocalDocQA 检索器
        :param embedding_model_path: 向量模型路径
        :param law_database_docs: 法条文档列表（Document 对象）
        :param device: 设备
        :param share: 是否共享 query/doc embedding 模型
        """
        self.device = torch.device(device)
        self.embedding_model_path = embedding_model_path
        law_database = init_knowledge_base(filepath=law_database_docs, sentence_size=1000)

        self.local_doc_qa = LocalDocQA()
        self.local_doc_qa.init_cfg(self.embedding_model_path)
        self.vector_store = self.local_doc_qa.init_knowledge_vector_store(law_database)

    def retrieve(self, query, top_k=5):
        """
        检索最相关的 top_k 个法条
        :param query: 查询语句
        :param top_k: 返回的法条数目
        :return: List of dict with keys 'id' and 'text'
        """
        related_docs_with_score = self.local_doc_qa.get_knowledge_based_answer(query, self.vector_store, topk=top_k)
        retrieved_docs = [related_docs_with_score[i][0].page_content for i in range(top_k)]
        return retrieved_docs
    
class RewardRetrievalFn(RewardFn):
    """
    Reward function for evaluating retrieval-based tasks.

    Rewards a response (e.g., query rewrite) if it helps retrieve the correct legal document(s).
    """
    
    def __init__(self, config: RewardConfig, retriever, top_k: int = 10):
        super().__init__(config)

        # model_path = "/home/liang/LUFFY-main/data/open-art/model_base/BGE-m3"
        # law_database_path = "/home/liang/LUFFY-main/data/open-art/model_base/article_base.json"
        # self.retriever = FAISS_Retriever(model_path, law_database_path)
        self.retriever = retriever
        self.top_k = top_k

    def __call__(self, input: RewardInput) -> RewardOutput:
        assert input.problem_type == RewardType.UNK, \
            f"Invalid problem type for retrieval: expected 'UNK', got {input.problem_type}"
        
        query_rewrite = input.model_response
        ground_truth = input.ground_truth.get("target", None)  # 'target'为合法法条内容或其标识符
        
        if ground_truth is None:
            return RewardOutput(reward=self.config.unk_error_reward, is_correct=False)

        refined_query, original_query, think_process = process_llm_output(query_rewrite)
        retrieved_docs = self.retriever.retrieve(refined_query, top_k=self.top_k)
        recall_hit = any(ground_truth in doc for doc in retrieved_docs)
        recall_score = 1.0 if recall_hit else 0
        # print("是否检索成功：", recall_score)

        # 如果 ground_truth 是单个字符串，变成列表以统一处理
        if isinstance(ground_truth, str):
            ground_truth = [ground_truth]
        
        completions = [[{"content": query_rewrite}]]
        solutions = ground_truth

        # 计算 format reward
        format_score = format_reward(completions)[0]

        # 计算共现词 reward
        cooccur_score = cooccurrence_reward(completions, solutions)[0]

        total_reward = 0.5 * recall_score + 0.25 * format_score + 0.25 * cooccur_score

        # integer reward
        # is_correct = recall_score > 0.6
        # if is_correct:
        #     return RewardOutput(reward=self.config.correct_reward, is_correct=True)
        # else:
        #     return RewardOutput(reward=self.config.incorrect_reward, is_correct=False)
        
        # float reward
        if total_reward>0.6:
            return RewardOutput(reward=total_reward, is_correct=True)
        else:
            return RewardOutput(reward=total_reward, is_correct=False)

    
class RewardMathFn(RewardFn):
    """
    Reward function for evaluating mathematical answers.

    This class implements the __call__ method to process the input and determine
    the reward based on the correctness of the provided answer compared to the ground truth.
    """

    def __call__(self, input: RewardInput) -> RewardOutput:
        assert input.problem_type == RewardType.MATH, \
            "Invalid problem type: expected 'MATH', but got '{}'".format(input.problem_type)
        
        problem = input.problem
        model_response = input.model_response
        
        # Extract solution.
        if THOUGHT_DELIMITER_START in model_response and THOUGHT_DELIMITER_END in model_response:
            model_solution = model_response.split(THOUGHT_DELIMITER_END)[1]
        else:
            return RewardOutput(reward=self.config.format_error_reward, is_correct=False)
        
        model_answer = extract_answer(model_solution)
        if model_answer is None:
            return RewardOutput(reward=self.config.format_error_reward, is_correct=False)

        # Process the ground truth(s)
        ground_truths = input.ground_truth.get("answer", None)
        if ground_truths is None:
            return RewardOutput(reward=self.config.unk_error_reward, is_correct=False)
        
        # Convert single answer to list for uniform processing
        if isinstance(ground_truths, (str, float, int)):
            ground_truths = [ground_truths]
            
        # Process each ground truth
        processed_ground_truths = []
        for truth in ground_truths:
            truth = str(truth)
            if "\\boxed" in truth:
                processed_truth = extract_answer(truth)
                if processed_truth is not None:
                    processed_ground_truths.append(processed_truth)
            else:
                processed_ground_truths.append(truth)
        
        if not processed_ground_truths:
            return RewardOutput(reward=self.config.unk_error_reward, is_correct=False)

        # Check against all possible correct answers
        for ground_truth in processed_ground_truths:
            is_correct = grade_answer_mathd(model_answer, ground_truth) or grade_answer_sympy(model_answer, ground_truth)
            if is_correct:
                return RewardOutput(reward=self.config.correct_reward, is_correct=True)

        # If latex heuristics fail and ORM is enabled, use LLM as ORM to evaluate correctness
        if self.config.use_math_orm:
            for ground_truth in processed_ground_truths:
                try:
                    orm_response = call_gemini_llm(
                        system_prompt=ORM_PROMPT,
                        prompt=ORM_USER_TEMPLATE.format(problem=problem, answer_1=model_answer, answer_2=ground_truth),
                        temperature=0.0,
                    )

                    if "[[YES]]" in orm_response:
                        return RewardOutput(reward=self.config.correct_reward, is_correct=True)
                except Exception as e:
                    print ("Error calling Gemini ORM, trying OAI RM")
                    orm_response = call_oai_rm_llm(
                        system_prompt=ORM_PROMPT,
                        prompt=ORM_USER_TEMPLATE.format(problem=problem, answer_1=model_answer, answer_2=ground_truth),
                        temperature=0.0,
                        model_id=OAI_RM_MODEL,
                    )
                    
                    if "[[YES]]" in orm_response:
                        return RewardOutput(reward=self.config.correct_reward, is_correct=True)
                    continue
                
        return RewardOutput(reward=self.config.incorrect_reward, is_correct=False)

# def deepscaler_reward_fn(solution_str: str, ground_truth: Union[str, List[str]], enable_llm = False):
#     reward_config = RewardConfig()
#     reward_config.use_math_orm = enable_llm
#     reward_fn = RewardMathFn(reward_config)
#     reward_response = reward_fn(RewardInput(problem=solution_str, problem_type=RewardType.MATH, model_response=solution_str, ground_truth={"answer": ground_truth}))
#     return reward_response.is_correct

# traditional retrieval reward
# def deepscaler_reward_fn(solution_str: str, ground_truth: Union[str, List[str]], enable_llm = False, retriever=None):
#     reward_config = RewardConfig()
#     reward_fn = RewardRetrievalFn(reward_config, retriever=retriever, top_k=10)
#     reward_input = RewardInput(
#         problem=solution_str,
#         problem_type=RewardType.UNK,
#         model_response=solution_str,
#         ground_truth={"target": ground_truth}
#     )
#     reward_response = reward_fn(reward_input)
#     return reward_response.is_correct

# mi reward
def deepscaler_reward_fn(solution_str: str, ground_truth: Union[str, List[str]], enable_llm = False, retriever=None, components = None):
    reward_fn = MIRewardRetrievalFn(
        config=RewardConfig(),
        components = components,
        retriever = retriever,
        use_mi_reward=True,
        hard_negative_k=8,
        temperature=0.1,
        alpha=0.7
    )
    reward_input = RewardInput(
        problem=solution_str,
        problem_type=RewardType.UNK,
        model_response=solution_str,
        ground_truth={"target": ground_truth}
    )
    reward_response = reward_fn(reward_input)
    return reward_response.reward, reward_response.is_correct

if __name__ == "__main__":
    # reward = RewardMathFn(RewardConfig)
    # input = RewardInput(problem="Let $P(x)=x^{4}+2 x^{3}-13 x^{2}-14 x+24$ be a polynomial with roots $r_{1}, r_{2}, r_{3}, r_{4}$. Let $Q$ be the quartic polynomial with roots $r_{1}^{2}, r_{2}^{2}, r_{3}^{2}, r_{4}^{2}$, such that the coefficient of the $x^{4}$ term of $Q$ is 1. Simplify the quotient $Q\\left(x^{2}\\right) / P(x)$, leaving your answer in terms of $x$. (You may assume that $x$ is not equal to any of $\\left.r_{1}, r_{2}, r_{3}, r_{4}\\right)$.", problem_type=RewardType.MATH, model_response="<think> I am omniscient. </think> The answer is \\boxed{24 + 14*x + (-13)*x^2 - 2*x^3 + x^4}.", ground_truth={"answer": ["10", "$x^{4}-2 x^{3}-13 x^{2}+14 x+24$"]})
    # output = reward(input)
    # print(output)

    config = RewardConfig()
    retrieval_fn = RewardRetrievalFn(config, top_k=10)

    # 输入
    reward_input = RewardInput(
        problem="Rewrite this query to retrieve the most relevant legal statute.",
        model_response="未登记结婚的事实同居关系解除方式",  # LLM 输出的格式
        ground_truth={"target": ["《中华人民共和国民法典》第一千零四十九条:要求结婚的男女双方应当亲自到婚姻登记机关申请结婚登记。符合本法规定的，予以登记发给结婚证。完成结婚登记，即确立婚姻关系。未办理结婚登记的，应当补办登记。"]}  # 正确法条
    )

    # 调用
    reward_output = retrieval_fn(reward_input)
    print(reward_output)
