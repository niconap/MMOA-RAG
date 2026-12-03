# Reward methods extracted from MMOA-RAG commit 6d78f7499f36862848e768713e0d64f02d241527.
# See NOTICE.md for attribution.
import re
from collections import Counter
import torch
from .normalize_answers import normalize_answer

class AuthorRewards:

    def get_selector_duplicate_reward(self, input_string, K_candidate):
        duplicate_reward = 0.0
        if input_string == '':
            return duplicate_reward
        pattern = '^(Document\\d+,)*(Document\\d+)$'
        if not re.match(pattern, input_string):
            duplicate_reward += -0.5
        input_list = input_string.split(',')
        input_list = [item.replace('Document', '') for item in input_list]
        numbers = input_list
        candidate_list = [str(i) for i in range(K_candidate)]
        for number in numbers:
            if number not in candidate_list:
                duplicate_reward += -0.5
        if len(numbers) != len(set(numbers)):
            duplicate_reward += -0.5
        return -1.0 if duplicate_reward < 0 else 0.0

    def normalize_answer_final(self, answer):
        pre_answer = answer.split('\n\n')[-1].split('Answer: ')[-1].split('The answer is: ')[-1]
        final_answer = normalize_answer(pre_answer)
        return final_answer

    def get_rewards(self, predict_answers, golden_answers, reward_metric_name='f1'):
        assert len(predict_answers) == len(golden_answers), 'The predicted and standard answers are not of equal length'
        rewards = []
        for i in range(len(predict_answers)):
            normalized_prediction = self.normalize_answer_final(predict_answers[i])
            normalized_ground_truth = self.normalize_answer_final(golden_answers[i])
            reward_metric = {'acc': 0.0, 'em': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
            if normalized_prediction == normalized_ground_truth:
                reward_metric['em'] = 1.0
            if normalized_ground_truth in normalized_prediction:
                reward_metric['acc'] = 1.0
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
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0
            reward_metric['f1'], reward_metric['precison'], reward_metric['recall'] = (f1, precision, recall)
            rewards.append(reward_metric[reward_metric_name])
        return torch.tensor(rewards).view(-1, 1)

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

    def get_qr_punish(self, predict_answers, mini_batch_subquestions):
        rewards = []
        for i in range(len(predict_answers)):
            if len(mini_batch_subquestions[i]) > 4:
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
