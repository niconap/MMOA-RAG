# Copyright 2024 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's TRL library.
# https://github.com/huggingface/trl/blob/v0.8.0/trl/trainer/ppo_trainer.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os
import sys
import warnings
from types import MethodType
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import torch
from accelerate.utils import DistributedDataParallelKwargs
from tqdm import tqdm
from transformers import GenerationConfig, Trainer, TrainerControl, TrainerState
from transformers.optimization import get_scheduler
from transformers.trainer import DEFAULT_CALLBACKS
from transformers.trainer_callback import CallbackHandler
from transformers.trainer_pt_utils import remove_dummy_checkpoint
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from transformers.utils import SAFE_WEIGHTS_NAME, WEIGHTS_NAME
from trl import PPOConfig, PPOTrainer
from trl.core import PPODecorators, logprobs_from_logits
from trl.models.utils import unwrap_model_for_generation
from typing_extensions import override

from ...extras.logging import get_logger
from ...extras.misc import AverageMeter, count_parameters, get_current_device, get_logits_processor
from ..callbacks import FixValueHeadModelCallback, SaveProcessorCallback
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler
from .evidence_gain import EvidenceGain
from .ppo_utils import dump_layernorm, get_rewards_from_server, replace_model, restore_layernorm

import re
import time
import json
import random
import faiss
import requests
import pandas as pd
from .normalize_answers import *
from collections import Counter
from fastchat.model import get_conversation_template
from transformers import LogitsProcessorList, LogitsProcessor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM


if TYPE_CHECKING:
    from datasets import Dataset
    from transformers import (
        DataCollatorWithPadding,
        PreTrainedTokenizer,
        ProcessorMixin,
        Seq2SeqTrainingArguments,
        TrainerCallback,
    )
    from trl import AutoModelForCausalLMWithValueHead

    from ...hparams import FinetuningArguments, GeneratingArguments, ModelArguments


logger = get_logger(__name__)

def remove_punctuation(text):
    punctuation = set('.,!?;:"()[]{}-')

    return ''.join(char for char in text if char not in punctuation)

def clean_and_split(text):
    cleaned_text = remove_punctuation(text).lower()
    words = cleaned_text.split()

    return words

def calculate_match_ratio(answer, document):
    common_words = {
        "in", "on", "at", "to", "for", "with", "by", "from", "about",
        "a", "an", "the",
        "it", "they", "we", "you", "he", "she", "i", "me", "my", "mine", "ours", "us", "your", "yours", "his", "hers", "their", "theirs",
        "and", "or", "but", "because", "if", "then", "than", "as",
        "is", "are", "was", "were", "do", "does", "did", "have", "has", "had", "having", "be", "been", "being",
        "not", "no", "nor", "none",
        "what", "where", "when", "who", "why", "how", "which", "whom", "whose",
        ".", ",", "!", "?", ";", ":", "-", "(", ")", "[", "]", "{", "}", "\"", "'", "...", "--", "/", "\\", "|", "<", ">", "=", "+", "*", "&", "^", "%", "$", "#", "@", "~", "`",
        "of", "that", "this", "these", "those", "such", "there", "here", "all", "any", "both", "each", "few", "more", "some", "most", "other", "another", "every", "either", "neither"
    }
    answer_words = [word for word in clean_and_split(answer) if word not in common_words]
    document_words = remove_punctuation(document).lower()
    match_count = sum(1 for word in answer_words if word in document_words)
    if len(answer_words) == 0:
        return 0.0
    match_ratio = match_count / (2*len(answer_words))

    return match_ratio

def sort_and_classify_documents(answer, documents):
    document_ratios = [(document, calculate_match_ratio(answer, document)) for document in documents]

    return_binary_list = [0] * len(document_ratios)
    for i in range(len(document_ratios)):
        doc_ratio = document_ratios[i]
        if doc_ratio[1] > 0:
            return_binary_list[i] = 1
        elif doc_ratio[1] == 0:
            pass

    return return_binary_list

def get_selector_metrics(predict_answer, golden_answer, candidate_documents):
    predict_binary_list = sort_and_classify_documents(predict_answer, candidate_documents)
    golden_binary_list = sort_and_classify_documents(golden_answer, candidate_documents)

    accuracy = accuracy_score(golden_binary_list, predict_binary_list)
    precision = precision_score(golden_binary_list, predict_binary_list)
    recall = recall_score(golden_binary_list, predict_binary_list)
    f1 = f1_score(golden_binary_list, predict_binary_list)

    return f1

# Mean pooling
def mean_pooling(token_embeddings, mask):
    token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.)
    sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]

    return sentence_embeddings

def get_embeddings(sentences, retriever_model, retriever_tokenizer):
    # Apply tokenizer
    sentences_input = retriever_tokenizer(sentences, padding=True, truncation=True, return_tensors='pt')
    if torch.cuda.is_available():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
        sentences_input = sentences_input.to(device)  # device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
        with torch.no_grad():  
            sentences_output = retriever_model(**sentences_input)

        # Compute token embeddings
        sentences_embedding = mean_pooling(sentences_output[0], sentences_input['attention_mask'])
        
        sentences_embedding = sentences_embedding.cpu().numpy()

        # Delete variables and empty cache
        del sentences_input, sentences_output
        torch.cuda.empty_cache()

    else:
        sentences_output = retriever_model(**sentences_input) 
        sentences_embedding = mean_pooling(sentences_output[0], sentences_input['attention_mask'])
        sentences_embedding = sentences_embedding.numpy()

    return sentences_embedding

def extract_questions_and_docs(response):
    """
    The question and the corresponding document list are extracted from the HTTP response.

    parameters:
    - response: requests.Response

    return:
    - List of extracted information, where each element is a dictionary containing key 'question' and value 'top_k_docs'.
    """
    results = response.json()

    extracted_info_dict = {}
    for result in results:
        question = result.get('question')
        top_k_docs = result.get('top_k_docs', [])
        extracted_info_dict[question] = top_k_docs

    return extracted_info_dict


class AllowedTokensLogitsProcessor(LogitsProcessor):
    def __init__(self, allowed_token_ids):
        self.allowed_token_ids = set(allowed_token_ids)
    
    def __call__(self, input_ids, scores):
        device = scores.device
        mask = torch.full(scores.shape, float('-inf'), device=device)
        mask[:, list(self.allowed_token_ids)] = 0
        scores = scores + mask
        
        return scores


import numpy as _mmoa_np
from pathlib import Path as _MmoaPath
from peft import get_peft_model_state_dict as _mmoa_get_adapter
from peft import set_peft_model_state_dict as _mmoa_set_adapter

class CustomPPOTrainer_QSG(PPOTrainer, Trainer):
    r"""
    Inherits PPOTrainer.
    """

    def __init__(
        self,
        model_args: "ModelArguments",
        training_args: "Seq2SeqTrainingArguments",
        finetuning_args: "FinetuningArguments",
        generating_args: "GeneratingArguments",
        callbacks: Optional[List["TrainerCallback"]],
        model: "AutoModelForCausalLMWithValueHead",
        reward_model: Optional["AutoModelForCausalLMWithValueHead"],
        ref_model: Optional["AutoModelForCausalLMWithValueHead"],
        tokenizer: "PreTrainedTokenizer",
        processor: Optional["ProcessorMixin"],
        data_collator: "DataCollatorWithPadding",
        train_dataset: Optional["Dataset"] = None,
        eval_dataset: Optional["Dataset"] = None,
    ) -> None:
        if eval_dataset is not None:
            raise NotImplementedError("PPOTrainer does not support eval dataset yet.")

        self.shared_reward_metric = os.environ.get("MMOA_SHARED_REWARD", "f1")
        if self.shared_reward_metric not in {"f1", "f2", "em", "evidence_gain"}:
            raise ValueError("MMOA_SHARED_REWARD must be 'f1', 'f2', 'em', or 'evidence_gain'.")

        backward_batch_size = training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps
        ppo_config = PPOConfig(
            model_name=model_args.model_name_or_path,
            learning_rate=training_args.learning_rate,
            mini_batch_size=training_args.per_device_train_batch_size,
            batch_size=backward_batch_size * finetuning_args.ppo_buffer_size,
            gradient_accumulation_steps=training_args.gradient_accumulation_steps,
            ppo_epochs=finetuning_args.ppo_epochs,
            gamma=1.0,                    # paper Table 6
            lam=0.95,                     # paper Table 6
            cliprange=0.2,                # paper Table 6
            cliprange_value=0.2,          # TRL 0.9.6 default; paper unspecified
            vf_coef=0.1,                  # paper Table 6 Eq. 10 alpha
            init_kl_coef=0.2,             # paper Table 6 max beta
            adap_kl_ctrl=True,            # authors' default adaptive KL
            max_grad_norm=training_args.max_grad_norm,
            seed=training_args.seed,
            optimize_device_cache=True,
            target=finetuning_args.ppo_target,
            use_score_scaling=finetuning_args.ppo_score_norm,
            use_score_norm=finetuning_args.ppo_score_norm,
            whiten_rewards=finetuning_args.ppo_whiten_rewards,
            accelerator_kwargs={"step_scheduler_with_optimizer": False},
            log_with=training_args.report_to[0] if training_args.report_to else None,
            project_kwargs={"logging_dir": training_args.logging_dir},
        )

        # Add deepspeed config
        if training_args.deepspeed_plugin is not None:
            ppo_config.accelerator_kwargs["kwargs_handlers"] = [
                DistributedDataParallelKwargs(find_unused_parameters=training_args.ddp_find_unused_parameters)
            ]
            ppo_config.accelerator_kwargs["deepspeed_plugin"] = training_args.deepspeed_plugin
            if ppo_config.log_with is not None:
                logger.warning("PPOTrainer cannot use external logger when DeepSpeed is enabled.")
                ppo_config.log_with = None

        # Create optimizer and scheduler
        if training_args.max_steps > 0:
            num_training_steps = training_args.max_steps
        else:
            total_train_batch_size = backward_batch_size * finetuning_args.ppo_buffer_size * training_args.world_size
            num_training_steps = training_args.num_train_epochs * math.ceil(
                len(train_dataset) / total_train_batch_size
            )

        optimizer = self.create_optimizer(model, training_args, finetuning_args)
        scheduler = self.create_scheduler(training_args, num_training_steps, optimizer)

        PPOTrainer.__init__(
            self,
            config=ppo_config,
            model=model,
            ref_model=ref_model,
            tokenizer=tokenizer,
            dataset=train_dataset,
            optimizer=optimizer,
            data_collator=data_collator,
            lr_scheduler=scheduler,
        )

        self.args = training_args
        self.model_args = model_args
        self.finetuning_args = finetuning_args
        # self.reward_model = reward_model
        self.current_device = get_current_device()  # patch for deepspeed training

        self.generation_config = GenerationConfig(
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=[self.tokenizer.eos_token_id] + self.tokenizer.additional_special_tokens_ids,
            **generating_args.to_dict(),
        )

        self.state = TrainerState()
        self.control = TrainerControl()
        self.is_deepspeed_enabled = getattr(self.accelerator.state, "deepspeed_plugin", None) is not None
        self.is_fsdp_enabled = getattr(self.accelerator.state, "fsdp_plugin", None) is not None
        callbacks = DEFAULT_CALLBACKS if callbacks is None else DEFAULT_CALLBACKS + callbacks
        self.callback_handler = CallbackHandler(
            callbacks, self.accelerator.unwrap_model(self.model), self.tokenizer, self.optimizer, self.lr_scheduler
        )
        if self.args.max_steps > 0:
            logger.info("max_steps is given, it will override any value given in num_train_epochs")

        self.amp_context = torch.autocast(self.current_device.type)
        warnings.simplefilter("ignore")  # remove gc warnings on ref model

        # if finetuning_args.reward_model_type == "full":
        #     if self.is_deepspeed_enabled:
        #         if not (
        #             getattr(reward_model.pretrained_model, "is_loaded_in_8bit", False)
        #             or getattr(reward_model.pretrained_model, "is_loaded_in_4bit", False)
        #         ):  # quantized models are already set on the correct device
        #             self.reward_model = self._prepare_deepspeed(self.reward_model)
        #     else:
        #         self.reward_model = self.accelerator.prepare_model(self.reward_model, evaluation_mode=True)

        self.add_callback(FixValueHeadModelCallback)

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        self.batch_size_1 = self.config.batch_size
        self.batch_size_2 = 2 * self.batch_size_1
        self.batch_size_3 = 3 * self.batch_size_1


    def extract_question(self, text):
        """
        Extract the question part from the given text.

        Parameters:
        text (str) -A string containing the question and other content

        Returns:
        str -Extracts the question string, or returns an empty string if not found
        """
        match = re.search(r'Question is:(.*?)Document0', text, re.DOTALL)
        if match:
            return match.group(1).strip()
        else:
            print("warning: cannot find the question.")
            return ""

    def extract_document(self, text, doc_number):
        """
        Extract the contents of a Document with the specified number.

        Parameters:
        text (str) -A string containing more than one Document
        doc_number (int): The number of the Document to extract

        Returns:
        str: The contents of the extracted Document, or an empty string if not found
        """
        if doc_number < 9:
            pattern = rf'Document{doc_number}:(.*?)(?=Document{doc_number + 1}:|$)'
        else:
            pattern = rf'Document{doc_number}:(.*?)(?=\n\nNow)'
        
        match = re.search(pattern, text, re.DOTALL)
        
        if match:
            return match.group(1).strip() 
        else:
            print(f"warning: cannot find Document {doc_number}.")
            return ""

    def convert_to_int_list(self, input_string):
        digits_list = []
        
        for char in input_string:
            if char.isdigit():
                digits_list.append(int(char))
        
        return digits_list

    def extract_digits(self, input_string, K_candidate):
        input_list = input_string.split(',')
        input_list = [item.replace("Document", "") for item in input_list]

        digits_list = []
        
        candidate_list = [str(i) for i in range(K_candidate)]
        for char in input_list:
            if char in candidate_list:
                digits_list.append(int(char))

        digits_list = digits_list[: K_candidate]

        my_list = digits_list
        unique_list = []
        for item in my_list:
            if item not in unique_list:
                unique_list.append(item)

        return_list = []
        for item in unique_list:
            if item >= 0 and item < K_candidate:
                return_list.append(item)
        
        return return_list

    def get_selector_duplicate_reward(self, input_string, K_candidate):
        duplicate_reward = 0.0

        if input_string == '':
            return duplicate_reward

        pattern = r"^(Document\d+,)*(Document\d+)$"
        
        if not re.match(pattern, input_string):
            duplicate_reward += -0.5
        
        input_list = input_string.split(',')
        input_list = [item.replace("Document", "") for item in input_list]
        numbers = input_list

        candidate_list = [str(i) for i in range(K_candidate)]
        for number in numbers:
            if number not in candidate_list:
                duplicate_reward += -0.5
        if len(numbers) != len(set(numbers)):
            duplicate_reward += -0.5
        
        return -1.0 if duplicate_reward < 0 else 0.0

    def get_answer_dict(self, answers_path):
        print('loading pairwise data to get golden_answer dict.')
        start_time = time.time()
        answers_pair = []
        with open(answers_path, 'r') as file:
            for line in file:
                answers_pair.append(json.loads(line))
        end_time = time.time()
        print('time consuming: {} seconds'.format(end_time - start_time))

        question_golden_answer_dict = {}
        for ans_pair in answers_pair:
            # question_golden_answer_dict[ans_pair['question'].replace(" ", "")] = ans_pair['golden_answer']  # nq_open
            question_golden_answer_dict[ans_pair['question'].replace(" ", "")] = ans_pair['answer']  # hotpotqa 2wikimultihopqa

        return question_golden_answer_dict

    def normalize_answer_final(self, answer):
        pre_answer = answer.split('\n\n')[-1].split('Answer: ')[-1].split('The answer is: ')[-1]
        final_answer = normalize_answer(pre_answer)
        return final_answer

    def get_rewards(self, predict_answers, golden_answers, reward_metric_name='f1'):  # torch.rand((self.config.mini_batch_size, 1))

        assert len(predict_answers) == len(golden_answers), "The predicted and standard answers are not of equal length"

        rewards = []
        for i in range(len(predict_answers)):
            # reward: metrics
            normalized_prediction = self.normalize_answer_final(predict_answers[i])
            normalized_ground_truth = self.normalize_answer_final(golden_answers[i])
            reward_metric = {"acc": 0.0, "em": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}

            if normalized_ground_truth and normalized_prediction == normalized_ground_truth:
                reward_metric['em'] = 1.0

            if normalized_ground_truth in normalized_prediction:# or normalized_prediction in normalized_ground_truth:
                reward_metric["acc"] = 1.0

            prediction_tokens = normalized_prediction.split()
            ground_truth_tokens = normalized_ground_truth.split()
            common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
            num_same = sum(common.values())
            
            if len(prediction_tokens) != 0:
                precision = 1.0 * num_same / len(prediction_tokens)
            else:
                precision = 0.0

            if len(ground_truth_tokens) != 0:
                recall = 1.0 * num_same / len(ground_truth_tokens)
            else:
                recall = 0.0

            if precision + recall != 0:
                f1 = (2 * precision * recall) / (precision + recall)
                f2 = (5 * precision * recall) / (4 * precision + recall)
            else:
                f1 = 0.0
                f2 = 0.0

            reward_metric['f1'], reward_metric['precison'], reward_metric['recall'] = f1, precision, recall
            reward_metric['f2'] = f2
            
            rewards.append(reward_metric[reward_metric_name])
            # temp_reward = (reward_metric['f1']+reward_metric['em']) / 2
            # rewards.append(temp_reward)

        return torch.tensor(rewards).view(-1, 1)

    def _evidence_bonuses(self, questions, passages, gold_answers):
        # The frozen weights below the trainable LoRA adapter are the merged SFT model.
        policy = self.accelerator.unwrap_model(self.model).pretrained_model
        if not hasattr(policy, "disable_adapter") or self.finetuning_args.ref_model:
            raise ValueError("Evidence gain requires LoRA on the merged Llama SFT model without a separate reference.")
        base = policy.get_base_model()
        if base.config.model_type != "llama" or self.is_fsdp_enabled or self.is_deepspeed_enabled:
            raise ValueError("Evidence gain requires an unsharded Llama policy on each PPO worker.")

        was_training = policy.training
        policy.eval()
        try:
            with policy.disable_adapter():
                bonuses = [
                    self.evidence_scorer.measure(base, question, docs, gold)[1]
                    for question, docs, gold in zip(questions, passages, gold_answers, strict=True)
                ]
        finally:
            policy.train(was_training)
        return torch.tensor(bonuses).view(-1, 1)

    def get_generator_punish(self, predict_answers):
        rewards = []
        for i in range(len(predict_answers)):
            predict_answer = predict_answers[i]
            words = predict_answer.split()
            word_count = len(words)

            score = 0.0
            if word_count > 30:
                score += -1.0
            
            rewards.append(score)
        
        return torch.tensor(rewards).view(-1, 1)

    def get_selector_rewards(self, predict_answers, golden_answers, mini_batch_candidate_docs, mini_batch_input_questions, mini_batch_selector_answers_text):

        assert len(predict_answers) == len(golden_answers), "The predicted and standard answers are not of equal length"

        rewards = []
        for i in range(len(predict_answers)):
            K_candidate_num = len(mini_batch_candidate_docs[i])
            score = self.get_selector_duplicate_reward(mini_batch_selector_answers_text[i], K_candidate_num)  # 0.0 or -0.5 (Penalize output duplicate content and content that is not doc id)
            if golden_answers[i] == 'yes' or golden_answers[i] == 'no':
                score += get_selector_metrics(predict_answers[i], mini_batch_input_questions[i], mini_batch_candidate_docs[i]) # yes or no
            else:
                score += get_selector_metrics(predict_answers[i], golden_answers[i], mini_batch_candidate_docs[i]) # not yes or no

            rewards.append(score)

        return torch.tensor(rewards).view(-1, 1)

    def get_selector_repeat_punish(self, mini_batch_selector_answers_text, mini_batch_candidate_docs):
        rewards = []
        for i in range(len(mini_batch_selector_answers_text)):
            K_candidate_num = len(mini_batch_candidate_docs[i])
            score = self.get_selector_duplicate_reward(mini_batch_selector_answers_text[i], K_candidate_num)  # 0.0 or -0.5 (Penalize output duplicate content and content that is not doc id)
            rewards.append(score)
        
        return torch.tensor(rewards).view(-1, 1)

    def get_qr_punish(self, predict_answers, mini_batch_subquestions):
        rewards = []
        for i in range(len(predict_answers)):
            if len(mini_batch_subquestions[i]) > 4:  # penalty for subq number
                score = -0.5
            else:
                score = 0.0
            
            sum_char_num = 0
            for subq in mini_batch_subquestions[i]:
                sum_char_num += len(subq)
            if sum_char_num > 300:
                score = -0.5
                
            rewards.append(score)
        
        return torch.tensor(rewards).view(-1, 1)

    def get_selector_prefix_role_prompt(self, question, top_k_docs):
        input_content = "Question is: {}\n\n".format(str(question))
        for doc_id in range(len(top_k_docs)):
            doc_content = top_k_docs[doc_id]#['content']
            input_content = input_content + "Document {}: {}\n\n".format(str(doc_id), str(doc_content))

        message = [
            {'role': 'system', 'content': "You are a helpful, respectful and honest assistant. Your task is to output the ID of the candidate Documents (0,1,2,...,{}) which are helpful in answering the Question.".format(len(top_k_docs)-1)}, 
            {'role': 'assistant', 'content': 'Okay, I will provide the ID of candidate Documents which are helpful in answering the Question.'},
            {'role': 'user', 'content': input_content},
            {'role': 'assistant', 'content': "OK, I received the Question and the candidate Documents."}
        ]

        return message

    def get_generator_prefix_role_prompt(self, question, top_k_docs):
        input_content = "Question is: {}\n\n".format(str(question))
        for doc_id in range(len(top_k_docs)):
            doc_content = top_k_docs[doc_id]#['content']
            input_content = input_content + "Document {}: {}\n\n".format(str(doc_id), str(doc_content))

        if len(top_k_docs) > 0:
            input_content = input_content + "Now, answer the Question: {}, based on the above Documents".format(str(question))
            message = [
            {'role': 'system', 'content': "You are a helpful, respectful and honest assistant. Your task is to predict the answer to the question based on the given documents. If you don't know the answer to a question, please don't share false information. Answer the question as accurately as possible."},
            {'role': 'assistant', 'content': 'Okay, I will provide the answer to the question based on the corresponding documents. Please provide the question and the corresponding documents.'},
            {'role': 'user', 'content': input_content},
            {'role': 'assistant', 'content': "OK, I received the Question and the corresponding Documents."}
        ]

        elif len(top_k_docs) == 0:
            input_content = input_content + "Now, answer the Question: {}.".format(str(question))
            message = [
            {'role': 'system', 'content': "You are a helpful, respectful and honest assistant. Your task is to predict the answer to the question. If you don't know the answer to a question, please don't share false information. Answer the question as accurately as possible."},
            {'role': 'assistant', 'content': 'Okay, I will provide the answer to the question. Please provide the question.'},
            {'role': 'user', 'content': input_content},
            {'role': 'assistant', 'content': "OK, I received the Question."}
        ]

        return message

    def get_selector_post_role_prompt(self, question, top_k_docs):

        return {'role': 'user', 'content': "Now, output the ID of the candidate Documents (0,1,2,...,{}) which are helpful in answering the Question: {}, for example, in the following format: Document0,Document4,Document6,Document7.".format(len(top_k_docs)-1, str(question), len(top_k_docs)-1)}

    def get_generator_post_role_prompt(self, top_docs):
        if len(top_docs) > 0:
            message = {'role': 'user', 'content': "Given the Question and the corresponding Documents, predict the answer to the Question as briefly and accurately as possible based on the Documents. Only give the brief and accurate answer with the form of **answer** and nothing else."}
        elif len(top_docs) == 0:
            message = {'role': 'user', 'content': "Given the Question, predict the answer to the Question as briefly and accurately as possible. Only give the brief and accurate answer with the form of **answer** and nothing else."}

        return message

    def get_generator_messages(self, question, top_docs):
        messages = self.get_generator_prefix_role_prompt(question, top_docs)
        messages.append(self.get_generator_post_role_prompt(top_docs))

        return messages

    def get_selector_messages(self, question, top_docs):
        messages = self.get_selector_prefix_role_prompt(question, top_docs)
        messages.append(self.get_selector_post_role_prompt(question, top_docs))

        return messages

    def get_qr_messages(self, question):
        messages = [
            {'role': 'system', 'content': "You are a professional assistant skilled at rewriting complex or unclear questions into simpler, more searchable subquestions."},
            {'role': 'assistant', 'content': 'Okay, I will provide the rewritten sub-questions.'},
            {'role': 'user', 'content': "Please help me rewrite or decompose the given questions into sub-questions, making them easier to search for answers in a search engine. The rewritten sub-questions must have logical connections and dependencies, without being overly repetitive in meaning. Additionally, avoid using vague demonstrative pronouns and similar terms"},
            {'role': 'assistant', 'content': 'Okay, I will provide the rewritten sub-questions.'},
            {'role': 'user', 'content': "Original question is '{}'. Now rewrite or decompose the original question into sub-questions according to the above requirements, and only output the rewritten subquestions in the format of one subproblem per line without any additional content. Additionally, avoid using vague demonstrative pronouns and similar terms, avoid the duplicate subquestions.".format(question)}
        ]

        return messages

    def trans_text_to_token(self, messages_list):
        # Create a list of input_ids for all messages in the batch
        input_ids_list = []
        for messages in messages_list:
            if self.tokenizer.chat_template is not None:
                input_ids = self.tokenizer.apply_chat_template(
                    messages,
                    return_tensors="pt",
                    add_generation_prompt=True,
                ).cuda()
            else:
                conv = get_conversation_template(generator_model_path)
                for message in messages:
                    conv.append_message(message["role"], message["content"])
                conv.append_message("assistant", "")
                input_ids = self.tokenizer(conv.get_prompt(), return_tensors="pt").input_ids.cuda()
            
            input_ids_list.append(input_ids)

        # Pad input_ids to the same length and create a single tensor
        input_ids_list = [input_ids.squeeze(0) for input_ids in input_ids_list]

        # print('messages_list', messages_list)
        # print('input_ids_list', input_ids_list)

        max_length = max(input_ids.size(0) for input_ids in input_ids_list)
        input_ids_padded = torch.stack([
            torch.cat([input_ids.new_full((max_length - input_ids.size(0),), self.tokenizer.eos_token_id), input_ids], dim=0)
            for input_ids in input_ids_list
        ], dim=0)

        attention_masks = torch.stack([
            torch.cat([torch.zeros(max_length - input_ids.size(0), dtype=torch.long), torch.ones(input_ids.size(0), dtype=torch.long)], dim=0)
            for input_ids in input_ids_list
        ], dim=0).cuda()

        temp_batch = {}
        temp_batch["input_ids"] = input_ids_padded
        temp_batch["attention_mask"] = attention_masks

        return temp_batch

    # === MMOA resume support (only active with MMOA_RESUMABLE_PPO=1) ===
    def prepare_dataloader(self, dataset, data_collator=None):
        # TRL 0.9.6 creates a shuffled, drop_last=True DataLoader.
        # Preserve those semantics, but give its sampler an independent,
        # fixed generator so replay on another Slurm allocation is possible.
        if os.environ.get("MMOA_RESUMABLE_PPO") != "1":
            return super().prepare_dataloader(dataset, data_collator)
        from datasets import Dataset
        if isinstance(dataset, Dataset):
            dataset = self._remove_unused_columns(dataset)
        gen = torch.Generator()
        gen.manual_seed(int(self.config.seed))
        return torch.utils.data.DataLoader(
            dataset, batch_size=self.config.batch_size,
            collate_fn=data_collator, shuffle=True, drop_last=True,
            generator=gen,
        )

    def _mmoa_resume_meta(self, completed_step, total_steps):
        meta = dict(
            version=1,
            completed_step=int(completed_step),
            total_steps=int(total_steps),
            world_size=int(self.accelerator.num_processes),
            per_device_batch=int(self.args.per_device_train_batch_size),
            gradient_accumulation=int(self.args.gradient_accumulation_steps),
            buffer_size=int(self.finetuning_args.ppo_buffer_size),
            dataset_size=len(self.dataset),
            seed=int(self.config.seed),
        )
        # Older F1 checkpoints have no reward field.
        if self.shared_reward_metric != "f1":
            meta["shared_reward_metric"] = self.shared_reward_metric
        return meta

    def _mmoa_save_resume_checkpoint(self, checkpoint, completed_step, total_steps):
        checkpoint = _MmoaPath(checkpoint)
        rank = self.accelerator.process_index
        if self.is_fsdp_enabled or self.is_deepspeed_enabled:
            raise RuntimeError('Resumable PPO supports ordinary DDP, not FSDP/DeepSpeed.')
        checkpoint.mkdir(parents=True, exist_ok=True)
        self.accelerator.wait_for_everyone()
        meta = self._mmoa_resume_meta(completed_step, total_steps)
        # Save per-worker stochastic state. All ranks MUST participate.
        rng = {
            'python': random.getstate(),
            'numpy': _mmoa_np.random.get_state(),
            'cpu': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device=torch.cuda.current_device()),
        }
        tmp = checkpoint / f'mmoa_rng_rank{rank}.pt.tmp'
        torch.save(rng, tmp)
        os.replace(tmp, checkpoint / f'mmoa_rng_rank{rank}.pt')
        if rank == 0:
            unwrapped = self.accelerator.unwrap_model(self.model)
            if not hasattr(unwrapped.pretrained_model, 'peft_config'):
                raise RuntimeError('Expected a PEFT LoRA model, refusing full-model checkpoint.')
            payload = {
                'meta': meta,
                'adapter': {k: v.detach().cpu().clone()
                            for k, v in _mmoa_get_adapter(unwrapped.pretrained_model).items()},
                'value_head': {k: v.detach().cpu().clone()
                               for k, v in unwrapped.v_head.state_dict().items()},
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.lr_scheduler.state_dict(),
                'kl_value': float(self.kl_ctl.value),
                'trl_current_step': int(self.current_step),
            }
            if self.config.use_score_scaling or self.config.use_score_norm:
                payload['running'] = {
                    k: getattr(self.running, k, None)
                    for k in ('mean', 'var', 'std', 'count')
                }
            tmp = checkpoint / 'mmoa_training_state.pt.tmp'
            torch.save(payload, tmp)
            os.replace(tmp, checkpoint / 'mmoa_training_state.pt')
        self.accelerator.wait_for_everyone()
        if rank == 0:
            # Marker is created *last*. Never resume a partially written dir.
            tmp = checkpoint / '_MMOA_RESUME_COMPLETE.tmp'
            tmp.write_text(f'{completed_step}\n')
            os.replace(tmp, checkpoint / '_MMOA_RESUME_COMPLETE')
            logger.info('MMOA_RESUME_CHECKPOINT_COMPLETE step=%s dir=%s', completed_step, checkpoint)
        self.accelerator.wait_for_everyone()

    def _mmoa_restore_checkpoint(self, path, dataiter, max_steps):
        checkpoint = _MmoaPath(path)
        rank = self.accelerator.process_index
        if not (checkpoint / '_MMOA_RESUME_COMPLETE').is_file():
            raise RuntimeError(f'Incomplete checkpoint: {checkpoint}')
        payload_path = checkpoint / 'mmoa_training_state.pt'
        rng_path = checkpoint / f'mmoa_rng_rank{rank}.pt'
        if not payload_path.is_file() or not rng_path.is_file():
            raise RuntimeError(f'Missing PPO training state for rank {rank} in {checkpoint}')
        saved = torch.load(payload_path, map_location='cpu', weights_only=False)
        meta = saved['meta']
        saved_metric = meta.get("shared_reward_metric", "f1")
        if saved_metric != self.shared_reward_metric:
            raise RuntimeError(
                f"Checkpoint used shared reward {saved_metric!r}, but this run uses "
                f"{self.shared_reward_metric!r}. Start the new reward from SFT in a separate directory."
            )
        completed = int(meta['completed_step'])
        if meta != self._mmoa_resume_meta(completed, max_steps):
            raise RuntimeError(f'PPO config/dataset/world-size mismatch: {meta}')
        if not 0 <= completed <= max_steps:
            raise RuntimeError(f'Invalid resume step {completed}')
        unwrapped = self.accelerator.unwrap_model(self.model)
        _mmoa_set_adapter(unwrapped.pretrained_model, saved['adapter'], adapter_name='default')
        unwrapped.v_head.load_state_dict(saved['value_head'], strict=True)
        self.optimizer.load_state_dict(saved['optimizer'])
        self.lr_scheduler.load_state_dict(saved['scheduler'])
        self.kl_ctl.value = float(saved['kl_value'])
        self.current_step = int(saved['trl_current_step'])
        if 'running' in saved:
            for k, v in saved['running'].items():
                if v is not None:
                    setattr(self.running, k, v)
        # Replay ONLY the DataLoader, not the model, until next unprocessed batch.
        # The fixed sampler generator reproduces the same order on all ranks.
        for _ in range(completed):
            try:
                next(dataiter)
            except StopIteration:
                dataiter = iter(self.dataloader)
                next(dataiter)
        # Replaying DataLoader can use RNG. Restore stochastic state AFTER replay.
        rng = torch.load(rng_path, map_location='cpu', weights_only=False)
        random.setstate(rng['python'])
        _mmoa_np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['cpu'])
        torch.cuda.set_rng_state(rng['cuda'], device=torch.cuda.current_device())
        self.state.global_step = completed
        self.accelerator.wait_for_everyone()
        logger.info('MMOA_RESUME_RESTORED rank=%s step=%s/%s', rank, completed, max_steps)
        return dataiter, completed

    # === End MMOA resume support ===

    def ppo_train(self, resume_from_checkpoint: Optional[str] = None) -> None:
        r"""
        Implements training loop for the PPO stage, like _inner_training_loop() in Huggingface's Trainer.
        """
        if resume_from_checkpoint is not None and os.environ.get("MMOA_RESUMABLE_PPO") != "1":
            raise ValueError("Set MMOA_RESUMABLE_PPO=1 to use the validated resume path.")

        total_train_batch_size = (
            self.args.per_device_train_batch_size
            * self.args.gradient_accumulation_steps
            * self.finetuning_args.ppo_buffer_size
            * self.args.world_size
        )
        if self.args.max_steps > 0:
            num_examples = total_train_batch_size * self.args.max_steps
            num_train_epochs = sys.maxsize
            max_steps = self.args.max_steps
            steps_in_epoch = self.args.max_steps
        else:
            len_dataloader = len(self.dataloader)
            num_examples = len(self.dataset)
            num_train_epochs = self.args.num_train_epochs
            max_steps = math.ceil(num_train_epochs * len_dataloader)
            steps_in_epoch = len_dataloader

        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        if self.is_world_process_zero():
            logger.info("***** Running training *****")
            logger.info("  Shared answer reward = %s", self.shared_reward_metric)
            logger.info("  Num examples = {:,}".format(num_examples))
            logger.info("  Num Epochs = {:,}".format(num_train_epochs))
            logger.info("  Instantaneous batch size per device = {:,}".format(self.args.per_device_train_batch_size))
            logger.info(
                "  Total train batch size (w. parallel, buffer, distributed & accumulation) = {:,}".format(
                    total_train_batch_size
                )
            )
            logger.info("  Gradient Accumulation steps = {:,}".format(self.args.gradient_accumulation_steps))
            logger.info("  Num optimization epochs per batch = {:,}".format(self.finetuning_args.ppo_epochs))
            logger.info("  Total training steps = {:,}".format(max_steps))
            logger.info("  Number of trainable parameters = {:,}".format(count_parameters(self.model)[0]))

        dataiter = iter(self.dataloader)
        start_step = 0
        if resume_from_checkpoint is not None:
            dataiter, start_step = self._mmoa_restore_checkpoint(
                resume_from_checkpoint, dataiter, max_steps
            )
        loss_meter = AverageMeter()
        reward_meter = AverageMeter()
        evidence_bonus_meter = AverageMeter()
        self.callback_handler.on_train_begin(self.args, self.state, self.control)

        answers_path = os.environ['MMOA_ANSWERS_PATH']  # runtime data path; rewards unchanged
        questions_golden_answers_dict = self.get_answer_dict(answers_path)
        if self.shared_reward_metric == "evidence_gain":
            # Use the SFT tokenizer's saved chat template, as in the offline replay.
            scorer_tokenizer = AutoTokenizer.from_pretrained(
                self.model_args.model_name_or_path, local_files_only=True
            )
            self.evidence_scorer = EvidenceGain(scorer_tokenizer)


        # selector: allowed_tokens
        allowed_tokens=['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ',', 'Document']
        allowed_token_ids = self.tokenizer.convert_tokens_to_ids(allowed_tokens)
        eos_token_id = self.tokenizer.eos_token_id
        allowed_token_ids.append(eos_token_id)
        # selector: create LogitsProcessor
        logits_processor = LogitsProcessorList([
            AllowedTokensLogitsProcessor(allowed_token_ids)
        ])

        kl_ctl_results_path = self.args.output_dir + '/kl_ctl.txt'
        with open(kl_ctl_results_path, 'a') as file:
            file.write('self.config.init_kl_coef: {}, self.config.target: {}, self.config.horizon: {}'.format(self.config.init_kl_coef, self.config.target, self.config.horizon) + '\n\n\n')

        print('self.batch_size_1: {}, self.config.mini_batch_size: {}'.format(self.batch_size_1, self.config.mini_batch_size))

        self.config.ppo_epochs = 2
        print('self.config.ppo_epochs: {}'.format(self.config.ppo_epochs))

        for step in tqdm(range(start_step, max_steps), disable=not self.is_local_process_zero()):

            kl_ctl_results_path = self.args.output_dir + '/kl_ctl.txt'
            with open(kl_ctl_results_path, 'a') as file:
                file.write('step: {}, '.format(step) + 'self.kl_ctl.value: {}'.format(self.kl_ctl.value) + '\n')

            try:
                batch = next(dataiter)
            except StopIteration:
                dataiter = iter(self.dataloader)
                batch = next(dataiter)

            # Get inputs
            self.model.eval()
            self.tokenizer.padding_side = "right"  # change padding side
            queries, responses, rewards = [], [], []

            QR_STEP = 1
            SELECTOR_STEP = 1
            GENERATOR_STEP= 1
            CRITIC_STEP = 100
            
            if step < CRITIC_STEP:
                self.config.batch_size = self.batch_size_3  # optimize 3 modules
            else:
                num = 0
                if step % QR_STEP == 0:
                    num += 1
                if step % SELECTOR_STEP == 0:
                    num += 1
                if step % GENERATOR_STEP == 0:
                    num += 1
                self.config.batch_size = num * self.batch_size_1  # optimize num modules

            torch.cuda.empty_cache() 

            # for idx in range(0, self.config.batch_size, self.config.mini_batch_size):
            for idx in range(0, self.batch_size_1, self.config.mini_batch_size):

                # get init text from mini_batch
                mini_batch = batch[idx : idx + self.config.mini_batch_size]

                init_texts = []
                for sub_idx in range(self.config.mini_batch_size):
                    init_text = self.tokenizer.decode(mini_batch["input_ids"][sub_idx], skip_special_tokens=True)
                    init_texts.append(init_text)
                
                mini_batch_input_questions = []
                mini_batch_input_candidate_docs = []
                for text in init_texts:
                    question = self.extract_question(text)
                    mini_batch_input_questions.append(question)
                    temp_docs = []
                    K_init_candidate = 10
                    for k in range(K_init_candidate):
                        temp_doc = self.extract_document(text, k)
                        temp_docs.append(temp_doc)
                    # random.shuffle(temp_docs)
                    mini_batch_input_candidate_docs.append(temp_docs)

                # ****************************************** query rewriter ******************************************
                mini_batch_qr_messages_list = []
                for i in range(len(mini_batch_input_questions)):
                    init_question = mini_batch_input_questions[i]
                    qr_messages = self.get_qr_messages(init_question)
                    mini_batch_qr_messages_list.append(qr_messages)
                
                ## encode text to input_ids
                mini_batch_token_with_mask = self.trans_text_to_token(mini_batch_qr_messages_list)
                ## get selected IDs of docs
                mini_batch_qr_inputs, mini_batch_qr_answers = self.get_inputs(mini_batch_token_with_mask)
                mini_batch_qr_answers_text = []
                for tem_i in range(len(mini_batch_qr_answers)):
                    temp_answer = self.tokenizer.decode(mini_batch_qr_answers[tem_i], skip_special_tokens=True)
                    mini_batch_qr_answers_text.append(temp_answer)
                mini_batch_subquestions = []
                for q_id in range(len(mini_batch_qr_answers_text)):
                    subq_text = mini_batch_qr_answers_text[q_id]
                    qr_answer_list = subq_text.split('\n')
                    qr_answer_list = [q.strip() for q in qr_answer_list]

                    if len(qr_answer_list) > 4 and len(qr_answer_list) <= 8:  # 5 6 7 8
                        qr_answer_list = qr_answer_list[:4]  # the number of subquestion can not be more than 4
                        print('Rewriting Subquestions exceeds 4 (5, 6, 7, 8) and only takes the first four.')
                    elif len(qr_answer_list) > 8:
                        qr_answer_list = [mini_batch_input_questions[q_id]]
                        print('There are more than 8 rewriting Subquestions, there is a problem, replace with the original question.')

                    mini_batch_subquestions.append(qr_answer_list)
                    init_q = mini_batch_input_questions[q_id]

                    qr_results_path = self.args.output_dir + '/context_query_rewriting.txt'
                    with open(qr_results_path, 'a') as file:
                        file.write(init_q + '\n')
                        for subq in qr_answer_list:
                            file.write(subq + '\n')
                        file.write('\n')

                if step < CRITIC_STEP:
                    queries.extend(mini_batch_qr_inputs)
                    responses.extend(mini_batch_qr_answers)
                else:
                    if step % QR_STEP == 0:
                        queries.extend(mini_batch_qr_inputs)
                        responses.extend(mini_batch_qr_answers)

                # ************** get retrieval docs **************
                questions = []
                for q_idx, subq_list in enumerate(mini_batch_subquestions):
                    original_q = mini_batch_input_questions[q_idx]
                    if not isinstance(original_q, str) or not original_q.strip():
                        raise ValueError(f'Invalid original question at index {q_idx}')
                    if not subq_list:
                        print('[QR_FALLBACK] No subquestions; using original question', flush=True)
                        subq_list = [original_q]
                        mini_batch_subquestions[q_idx] = subq_list
                    for subq_idx, subq in enumerate(subq_list):
                        if not isinstance(subq, str) or not subq.strip():
                            print(
                                f'[QR_FALLBACK] Empty subquestion at index {q_idx}:{subq_idx}; using original question',
                                flush=True,
                            )
                            subq = original_q
                            subq_list[subq_idx] = subq
                        if subq_idx < 4:
                            questions.append(subq)
                if len(questions) > 100:
                    raise RuntimeError(
                        f'Retriever request exceeds 100 questions: {len(questions)}'
                    )
                
                current_device = torch.cuda.current_device()  # getting gpu number
                # print(current_device)
                url = os.environ['MMOA_RETRIEVER_URL_TEMPLATE'].format(device=current_device)
                data = {
                    'questions': questions,
                    'N': 10
                }
                response = requests.post(url, json=data, timeout=180)
                if response.status_code >= 400:
                    print(
                        f"[RETRIEVER_HTTP_ERROR] HTTP {response.status_code} URL={response.url}",
                        flush=True,
                    )
                    print(
                        f"[RETRIEVER_RESPONSE] {response.text[:4000]!r}",
                        flush=True,
                    )
                    print(
                        f"[RETRIEVER_REQUEST_BODY] {response.request.body[:4000]!r}",
                        flush=True,
                    )
                response.raise_for_status()
                qr_all_subquestions_docs_dict = extract_questions_and_docs(response)

                shuffled_all_top_docs = []
                for i in range(len(mini_batch_subquestions)):
                    subq_list = mini_batch_subquestions[i][:4]  # number of subquestion not exceed 4
                    num_docs_per_subq_dict = {'1': [10], '2': [5,5], '3': [4,3,3], '4': [3,3,2,2], '5': [2,2,2,2,2]}
                    num_docs_per_subq = num_docs_per_subq_dict[str(len(subq_list))]
                    temp_doc_list = [] 
                    for subq_id in range(len(subq_list)):
                        subq = subq_list[subq_id]
                        temp_doc_list = temp_doc_list + qr_all_subquestions_docs_dict[subq][: num_docs_per_subq[subq_id]]
                    shuffled_all_top_docs.append(temp_doc_list)
                
                mini_batch_input_candidate_docs = shuffled_all_top_docs

                # ****************************************** selector ******************************************
                ## construct input messages of selector
                mini_batch_messages_list = []
                for batch_i in range(len(mini_batch_input_questions)):
                    question = mini_batch_input_questions[batch_i]
                    top_docs = mini_batch_input_candidate_docs[batch_i]
                    selector_messages = self.get_selector_messages(question, top_docs)
                    mini_batch_messages_list.append(selector_messages)

                    question_results_path = self.args.output_dir + '/context_question.txt'
                    with open(question_results_path, 'a') as file:
                        file.write(question + '\n')

                ## encode text to input_ids
                mini_batch_token_with_mask = self.trans_text_to_token(mini_batch_messages_list)
                ## get selected IDs of docs
                mini_batch_selector_inputs, mini_batch_selector_answers = self.get_inputs(mini_batch_token_with_mask, logits_processor)
                mini_batch_selector_answers_text = []
                for tem_i in range(len(mini_batch_selector_answers)):
                    temp_answer = self.tokenizer.decode(mini_batch_selector_answers[tem_i], skip_special_tokens=True)
                    mini_batch_selector_answers_text.append(temp_answer)
                mini_batch_selected_docs_ID = []
                for temp_i in range(len(mini_batch_selector_answers_text)):
                    answer = mini_batch_selector_answers_text[temp_i]
                    K_candidate_num = len(mini_batch_input_candidate_docs[temp_i])
                    number_answer = self.extract_digits(answer, K_candidate_num)

                    selector_results_path = self.args.output_dir + '/context_selector.txt'
                    with open(selector_results_path, 'a') as file:
                        # line = ' '.join(map(str, number_answer))
                        file.write(answer + '\n')

                    mini_batch_selected_docs_ID.append(number_answer)

                if step < CRITIC_STEP:
                    queries.extend(mini_batch_selector_inputs)
                    responses.extend(mini_batch_selector_answers)
                else:
                    if step % SELECTOR_STEP == 0:
                        queries.extend(mini_batch_selector_inputs)
                        responses.extend(mini_batch_selector_answers)

                # ****************************************** generator ******************************************
                ## construct input messages of generator
                mini_batch_messages_list = []
                mini_batch_selected_docs = []
                for batch_i in range(len(mini_batch_input_questions)):
                    question = mini_batch_input_questions[batch_i]
                    top_docs = mini_batch_input_candidate_docs[batch_i]
                    selected_IDs = mini_batch_selected_docs_ID[batch_i]
                    generator_candidate_docs = []
                    for temp_id in selected_IDs:
                        generator_candidate_docs.append(top_docs[temp_id])
                    mini_batch_selected_docs.append(generator_candidate_docs)
                    generator_messages = self.get_generator_messages(question, generator_candidate_docs)
                    mini_batch_messages_list.append(generator_messages)
                ## encode text to ids
                mini_batch_token_with_mask = self.trans_text_to_token(mini_batch_messages_list)
                ## get final answers
                mini_batch_generator_inputs, mini_batch_generator_answers = self.get_inputs(mini_batch_token_with_mask)

                if step < CRITIC_STEP:
                    queries.extend(mini_batch_generator_inputs)
                    responses.extend(mini_batch_generator_answers)
                else:
                    if step % GENERATOR_STEP == 0:
                        queries.extend(mini_batch_generator_inputs)
                        responses.extend(mini_batch_generator_answers)

                # ****************************************** rewards ******************************************
                ## get golden answers
                golden_answers = []
                for batch_i in range(len(mini_batch_input_questions)):
                    question = mini_batch_input_questions[batch_i]
                    try:
                        golden_answers.append(questions_golden_answers_dict[question.replace(" ", "")])
                    except KeyError:
                        golden_answers.append("")
                        print('KeyError: {}'.format(question))

                ## get predict answers
                predict_answers = []
                for response_ids in mini_batch_generator_answers:
                    predict_answer = self.tokenizer.decode(response_ids, skip_special_tokens=True)
                    predict_answer = predict_answer.replace("*", "")
                    predict_answers.append(predict_answer)
                
                for temp_id in range(len(predict_answers)):
                    pred_ans = predict_answers[temp_id]
                    gold_ans = golden_answers[temp_id]
                    generator_results_path = self.args.output_dir + '/context_generator.txt'
                    with open(generator_results_path, 'a') as file:
                        file.write(pred_ans + '\t||\t' + gold_ans + '\n')

                reward_metric = self.shared_reward_metric
                if reward_metric == "evidence_gain":
                    mini_batch_rewards = self.get_rewards(predict_answers, golden_answers, reward_metric_name="f1")
                    bonuses = self._evidence_bonuses(
                        mini_batch_input_questions, mini_batch_selected_docs, golden_answers
                    )
                    mini_batch_rewards += bonuses
                    evidence_bonus_meter.update(bonuses.mean().item(), n=len(bonuses))
                else:
                    mini_batch_rewards = self.get_rewards(predict_answers, golden_answers, reward_metric_name=reward_metric)
                mini_batch_rewards_selctor_aindoc = self.get_selector_rewards(predict_answers, golden_answers, mini_batch_input_candidate_docs, mini_batch_input_questions, mini_batch_selector_answers_text)
                
                mini_batch_repeat_punish = self.get_selector_repeat_punish(mini_batch_selector_answers_text, mini_batch_input_candidate_docs)
                mini_batch_qr_punish = self.get_qr_punish(predict_answers, mini_batch_subquestions)
                mini_batch_generator_punish = self.get_generator_punish(predict_answers)  # penalty for generated answer which are too long

                # rewards of different modules
                if step < CRITIC_STEP:
                    rewards.extend(mini_batch_rewards+mini_batch_qr_punish)  # reward for qr
                    rewards.extend(mini_batch_rewards+mini_batch_repeat_punish)  # reward for selector
                    rewards.extend(mini_batch_rewards+mini_batch_generator_punish)  # reward for generator
                else:
                    if step % QR_STEP == 0:
                        rewards.extend(mini_batch_rewards+mini_batch_qr_punish)
                    if step % SELECTOR_STEP == 0:
                        rewards.extend(mini_batch_rewards+mini_batch_repeat_punish)
                    if step % GENERATOR_STEP == 0:
                        rewards.extend(mini_batch_rewards+mini_batch_generator_punish)

                reward_qr = (mini_batch_rewards+mini_batch_qr_punish).mean().item()
                reward_selctor_aindoc = mini_batch_rewards_selctor_aindoc.mean().item()
                reward_generator_final = mini_batch_rewards.mean().item()

                reward_qr_path = self.args.output_dir+'/reward_qr.txt'
                with open(reward_qr_path, 'a') as file:
                    file.write(str(reward_qr) + '\n')
                reward_selctor_aindoc_path = self.args.output_dir+'/reward_selctor_aindoc.txt'
                with open(reward_selctor_aindoc_path, 'a') as file:
                    file.write(str(reward_selctor_aindoc) + '\n')
                reward_generator_final_path = self.args.output_dir+'/reward_generator_final.txt'
                with open(reward_generator_final_path, 'a') as file:
                    file.write(str(reward_generator_final) + '\n')

            # Run PPO step
            self.model.train()

            # print('********begin step********')
            stats = self.step(queries, responses, rewards)
            # print('********end step********')

            # MMOA-RAG paper Appendix D.2 Table 6: beta_min=0.06, beta_max=0.20.
            # The released trainer only applies a floor of 0.05. Clamp the
            # adaptive controller after TRL's PPO step, without changing the
            # TRL update, to follow the published interval.
            self.kl_ctl.value = min(0.20, max(0.06, self.kl_ctl.value))

            self.tokenizer.padding_side = "left"  # restore padding side
            loss_meter.update(float(stats["ppo/loss/total"]), n=len(rewards))
            reward_meter.update(torch.stack(rewards).mean().item(), n=len(rewards))

            if self.config.log_with is not None:
                try:
                    batch["query"] = self.tokenizer.batch_decode(queries, skip_special_tokens=True)
                    batch["response"] = self.tokenizer.batch_decode(responses, skip_special_tokens=True)
                    self.log_stats(stats, batch, rewards)
                except Exception:
                    logger.warning("Failed to save stats due to unknown errors.")

            self.state.global_step += 1
            self.callback_handler.on_step_end(self.args, self.state, self.control)

            if self.is_local_process_zero() and (step + 1) % self.args.logging_steps == 0:
                logs = dict(
                    loss=round(loss_meter.avg, 4),
                    reward=round(reward_meter.avg, 4),
                    learning_rate=stats["ppo/learning_rate"],
                    epoch=round(step / steps_in_epoch, 2),
                )
                if self.shared_reward_metric == "evidence_gain":
                    logs["evidence_bonus"] = round(evidence_bonus_meter.avg, 4)
                    evidence_bonus_meter.reset()
                tqdm.write(str(logs))
                logs["step"] = step
                self.state.log_history.append(logs)
                self.callback_handler.on_log(self.args, self.state, self.control, logs)
                loss_meter.reset()
                reward_meter.reset()

            mmoa_deadline = int(os.environ.get('MMOA_PPO_STOP_EPOCH', '0'))
            mmoa_time_up = mmoa_deadline > 0 and time.time() >= mmoa_deadline
            mmoa_test_stop = int(os.environ.get('MMOA_PPO_STOP_AFTER_STEP', '0'))
            mmoa_pause = mmoa_time_up or (mmoa_test_stop > 0 and step + 1 >= mmoa_test_stop)
            mmoa_save_due = (
                (step + 1) % self.args.save_steps == 0
                or (step + 1) == max_steps
                or mmoa_pause
            )
            if mmoa_save_due:
                checkpoint_dir = os.path.join(
                    self.args.output_dir,
                    "{}-{}".format(PREFIX_CHECKPOINT_DIR, self.state.global_step),
                )
                self.save_model(checkpoint_dir)
                if os.environ.get('MMOA_RESUMABLE_PPO') == '1':
                    self._mmoa_save_resume_checkpoint(
                        checkpoint_dir, self.state.global_step, max_steps
                    )
                self.callback_handler.on_save(self.args, self.state, self.control)
            if mmoa_pause:
                logger.warning('MMOA_PPO_PAUSED_AT_STEP %s (deadline or test stop)', self.state.global_step)
                break

            if self.control.should_epoch_stop or self.control.should_training_stop:
                break

        self.callback_handler.on_train_end(self.args, self.state, self.control)

    @override
    def create_optimizer(
        self,
        model: "AutoModelForCausalLMWithValueHead",
        training_args: "Seq2SeqTrainingArguments",
        finetuning_args: "FinetuningArguments",
    ) -> "torch.optim.Optimizer":
        optimizer = create_custom_optimizer(model, training_args, finetuning_args)
        if optimizer is None:
            decay_params, nodecay_params = [], []
            decay_param_names = self.get_decay_parameter_names(model)
            for name, param in model.named_parameters():
                if param.requires_grad:
                    if name in decay_param_names:
                        decay_params.append(param)
                    else:
                        nodecay_params.append(param)

            optim_class, optim_kwargs = Trainer.get_optimizer_cls_and_kwargs(training_args)
            param_groups = [
                dict(params=nodecay_params),
                dict(params=decay_params, weight_decay=training_args.weight_decay),
            ]
            optimizer = optim_class(param_groups, **optim_kwargs)

        return optimizer

    @override
    def create_scheduler(
        self, training_args: "Seq2SeqTrainingArguments", num_training_steps: int, optimizer: "torch.optim.Optimizer"
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(training_args, num_training_steps, optimizer)
        lr_scheduler = get_scheduler(
            training_args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=training_args.get_warmup_steps(num_training_steps),
            num_training_steps=num_training_steps,
        )
        return lr_scheduler

    @torch.no_grad()
    def get_inputs(self, batch: Dict[str, "torch.Tensor"], logits_processor=[]) -> Tuple[List["torch.Tensor"], List["torch.Tensor"]]:
        r"""
        Generates model's responses given queries.
        """
        if batch["input_ids"].size(0) == 1:  # handle llama2 ppo with gradient accumulation > 1
            start_index = (batch["input_ids"][0] != self.tokenizer.pad_token_id).nonzero()[0].item()
            for k, v in batch.items():
                batch[k] = v[:, start_index:]

        with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
            unwrapped_model: "AutoModelForCausalLMWithValueHead" = self.accelerator.unwrap_model(self.model)
            if self.model_args.upcast_layernorm:
                layernorm_params = dump_layernorm(unwrapped_model)
            
            if len(logits_processor) != 0:
                generate_output: "torch.Tensor" = unwrapped_model.generate(
                    generation_config=self.generation_config, logits_processor=logits_processor, max_new_tokens=29, **batch
                )
            elif len(logits_processor) == 0:
                generate_output: "torch.Tensor" = unwrapped_model.generate(
                    generation_config=self.generation_config, logits_processor=get_logits_processor(), max_new_tokens=100, **batch
                )

            if self.model_args.upcast_layernorm:
                restore_layernorm(unwrapped_model, layernorm_params)

        query = batch["input_ids"].detach().cpu()
        response = generate_output[:, batch["input_ids"].size(-1) :].detach().cpu()
        queries, responses = [], []
        for i in range(len(query)):
            query_start_index = (query[i] != self.tokenizer.pad_token_id).nonzero()[0].item()
            response_indexes = (response[i] != self.tokenizer.pad_token_id).nonzero()

            if len(response_indexes) == 0:  # allow empty response
                response_length = 1
            elif self.tokenizer.eos_token_id == self.tokenizer.pad_token_id:  # include eos token
                response_length = response_indexes[-1].item() + 2
            else:
                response_length = response_indexes[-1].item() + 1

            queries.append(query[i, query_start_index:])  # remove padding from left
            responses.append(response[i, :response_length])  # remove padding from right

        return queries, responses

    # @torch.no_grad()
    # def get_rewards(
    #     self,
    #     queries: List["torch.Tensor"],
    #     responses: List["torch.Tensor"],
    # ) -> List["torch.Tensor"]:
    #     r"""
    #     Computes scores using given reward model.

    #     Both inputs and outputs are put on CPU.
    #     """
    #     if self.finetuning_args.reward_model_type == "api":
    #         token_ids = [torch.cat((q, r), dim=-1).tolist() for q, r in zip(queries, responses)]
    #         messages = self.tokenizer.batch_decode(token_ids, skip_special_tokens=False)
    #         return get_rewards_from_server(self.reward_model, messages)

    #     batch: Dict[str, "torch.Tensor"] = self.prepare_model_inputs(queries, responses)
    #     unwrapped_model: "AutoModelForCausalLMWithValueHead" = self.accelerator.unwrap_model(self.model)

    #     if self.finetuning_args.reward_model_type == "lora":
    #         replace_model(unwrapped_model, target="reward")
    #         reward_model = self.model
    #     else:
    #         reward_model = self.reward_model

    #     with unwrap_model_for_generation(reward_model, self.accelerator), self.amp_context:  # support bf16
    #         values: "torch.Tensor" = reward_model(**batch, return_dict=True, use_cache=False)[-1]

    #     if self.finetuning_args.reward_model_type == "lora":
    #         replace_model(unwrapped_model, target="default")

    #     rewards = values.gather(dim=-1, index=(batch["attention_mask"].sum(dim=-1, keepdim=True) - 1))
    #     return rewards.float().detach()  # use fp32 type

    @override
    @PPODecorators.empty_device_cache()
    def batched_forward_pass(
        self,
        model: "AutoModelForCausalLMWithValueHead",
        queries: "torch.Tensor",
        responses: "torch.Tensor",
        model_inputs: Dict[str, Any],
        return_logits: bool = False,
        response_masks: Optional["torch.Tensor"] = None,
    ) -> Tuple["torch.Tensor", Optional["torch.Tensor"], "torch.Tensor", "torch.Tensor"]:
        r"""
        Calculates model outputs in multiple batches.

        Subclass and override to inject custom behavior.
        """
        bs = len(queries)
        fbs = self.config.mini_batch_size
        all_logprobs = []
        all_logits = []
        all_masks = []
        all_values = []

        for i in range(math.ceil(bs / fbs)):
            input_kwargs = {key: value[i * fbs : (i + 1) * fbs] for key, value in model_inputs.items()}
            query_batch = queries[i * fbs : (i + 1) * fbs]
            response_batch = responses[i * fbs : (i + 1) * fbs]
            if response_masks is not None:
                response_masks_batch = response_masks[i * fbs : (i + 1) * fbs]
            input_ids = input_kwargs["input_ids"]
            attention_mask = input_kwargs["attention_mask"]

            with self.amp_context:  # support bf16
                logits, _, values = model(**input_kwargs, return_dict=True, use_cache=False)

            logprobs = logprobs_from_logits(logits[:, :-1, :], input_ids[:, 1:])
            masks = torch.zeros_like(attention_mask)
            masks[:, :-1] = attention_mask[:, 1:]

            for j in range(len(query_batch)):
                start = len(query_batch[j]) - 1
                if attention_mask[j, 0] == 0:  # offset left padding
                    start += attention_mask[j, :].nonzero()[0].item()
                end = start + len(response_batch[j])

                if response_masks is not None:
                    response_masks_batch = torch.cat((torch.zeros_like(query_batch[j]), response_masks_batch[j]))[1:]

                masks[j, :start] = 0
                masks[j, end:] = 0
                if response_masks is not None:
                    masks[j, start:end] = masks[j, start:end] * response_masks_batch[j][start:end]

            if return_logits:
                all_logits.append(logits)
            else:
                del logits

            all_values.append(values)
            all_logprobs.append(logprobs)
            all_masks.append(masks)

        return (
            torch.cat(all_logprobs),
            torch.cat(all_logits)[:, :-1] if return_logits else None,
            torch.cat(all_values)[:, :-1],
            torch.cat(all_masks)[:, :-1],
        )

    @override
    def save_model(self, output_dir: Optional[str] = None) -> None:
        r"""
        Saves model checkpoint.

        Subclass and override to inject custom behavior.
        """
        if output_dir is None:
            output_dir = self.args.output_dir

        if self.is_fsdp_enabled or self.is_deepspeed_enabled:
            try:
                state_dict = self.accelerator.get_state_dict(self.model)  # must be called at all ranks
                if self.args.should_save:
                    self._save(output_dir, state_dict=state_dict)
            except ValueError:
                logger.warning(
                    " stage3_gather_16bit_weights_on_model_save=false. Saving the full checkpoint instead,"
                    " use zero_to_fp32.py to recover weights"
                )
                if self.args.should_save:
                    self._save(output_dir, state_dict={})
                # remove the dummy state_dict
                remove_dummy_checkpoint(self.args.should_save, output_dir, [WEIGHTS_NAME, SAFE_WEIGHTS_NAME])
                self.model.save_checkpoint(output_dir)

        elif self.args.should_save:
            unwrapped_model: "AutoModelForCausalLMWithValueHead" = self.accelerator.unwrap_model(self.model)
            self._save(output_dir, state_dict=unwrapped_model.state_dict())
