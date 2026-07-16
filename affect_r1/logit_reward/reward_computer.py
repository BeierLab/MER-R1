"""Token-level micro confidence rewards used by MER-R1."""

import os
import re
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

# 使用新的模块
try:
    from .emotion_token_map import EmotionTokenMap, create_emotion_token_map
    from .logit_scorer_v2 import LogitScorerV2, create_logit_scorer
except ImportError:
    from emotion_token_map import EmotionTokenMap, create_emotion_token_map
    from logit_scorer_v2 import LogitScorerV2, create_logit_scorer


@dataclass
class LogitRewardConfig:
    """Configuration for the tokenizer-dependent emotion map."""
    mapping_depth: str = "full"
    cache_path: Optional[str] = None


class LogitRewardComputer:
    """Compare answer-token confidence with and without the reasoning trace."""
    
    def __init__(
        self,
        token_map: EmotionTokenMap,
        config: Optional[LogitRewardConfig] = None,
        tokenizer=None,
    ):
        """
        初始化 Reward 计算器
        
        Args:
            token_map: 情感 Token 映射表
            config: 配置对象
            tokenizer: tokenizer
        """
        self.token_map = token_map
        self.config = config or LogitRewardConfig()
        self.tokenizer = tokenizer or token_map.tokenizer
        
        self.scorer = create_logit_scorer(token_map=token_map)
    
    def _find_all_answer_tags(self, token_ids: torch.Tensor) -> Tuple[List[int], List[int]]:
        """
        找到所有 <answer> 和 </answer> 的位置
        
        策略：
        1. 找所有 'answer' token
        2. 检查前后 token 判断是 <answer> 还是 </answer>
        
        Returns:
            (start_positions, end_positions): 
            - start_positions: 每个 <answer> 之后内容开始的位置
            - end_positions: 每个 </answer> 开始的位置
        """
        seq_len = token_ids.size(0)
        start_positions = []
        end_positions = []
        
        for i in range(seq_len):
            decoded = self.tokenizer.decode([token_ids[i].item()])
            decoded_lower = decoded.lower().strip()
            
            # 检查是否是 'answer' token
            if decoded_lower == 'answer':
                # 检查前一个 token
                prev_decoded = ""
                if i > 0:
                    prev_decoded = self.tokenizer.decode([token_ids[i-1].item()])
                
                # 检查后一个 token
                next_decoded = ""
                if i + 1 < seq_len:
                    next_decoded = self.tokenizer.decode([token_ids[i+1].item()])
                
                # 判断是 <answer> 还是 </answer>
                # <answer>: 前面是 '<' 或以 '<' 结尾，后面以 '>' 开头
                # </answer>: 前面是 '</' 或以 '</' 结尾
                
                is_open_tag = False
                is_close_tag = False
                
                # 检查是否是 </answer>
                if '</' in prev_decoded or prev_decoded.endswith('/'):
                    is_close_tag = True
                # 检查是否是 <answer>
                elif prev_decoded.endswith('<') or prev_decoded.strip() == '<':
                    # 确保不是 </，需要检查前面不是 /
                    if not prev_decoded.endswith('</') and not prev_decoded.endswith('/'):
                        is_open_tag = True
                elif '><' in prev_decoded:
                    # 如 '><' token，说明是 ><answer>
                    is_open_tag = True
                
                # 根据标签类型添加位置
                if is_open_tag and next_decoded.startswith('>'):
                    # <answer> 标签
                    # 检查 '>' 后面是否有其他内容（如 '>worry' tokenized 成 '>w'）
                    if len(next_decoded.strip()) > 1:
                        # '>' 和 answer 内容的第一个字符合并了，需要包含这个 token
                        start_positions.append(i + 1)  # 从 '>w...' 开始
                    else:
                        # '>' 是单独的 token，内容从下一个 token 开始
                        start_positions.append(i + 2)  # 跳过 'answer' 和 '>'
                elif is_close_tag:
                    # </answer> 标签
                    # 找到 '</' 的位置
                    end_pos = i - 1  # '</' token 的位置
                    # 如果前一个 token 包含 '</' 但还有其他内容，需要特殊处理
                    if '</' in prev_decoded and prev_decoded != '</':
                        # 如 '.</' 的情况，</answer> 的内容结束在这个 token 之前的文本部分
                        end_pos = i - 1
                    end_positions.append(end_pos)
        
        return start_positions, end_positions
    
    def _extract_answer_region(
        self,
        token_ids: torch.Tensor,
    ) -> Tuple[int, int]:
        """
        提取最后一个 <answer>...</answer> 区域的位置
        
        注意：prompt 中可能包含 <answer></answer> 示例，
        所以我们需要找最后一个匹配的 <answer>...</answer> 对
        
        Returns:
            (start, end): answer 内容的起始和结束位置
        """
        start_positions, end_positions = self._find_all_answer_tags(token_ids)
        
        if not start_positions or not end_positions:
            return -1, -1
        
        # 取最后一个 <answer> 和最后一个 </answer>
        # 它们应该是匹配的一对
        last_start = start_positions[-1]
        last_end = end_positions[-1]
        
        # 验证：end 应该在 start 之后
        if last_end <= last_start:
            # 可能有配对问题，尝试从后往前找匹配
            for end in reversed(end_positions):
                for start in reversed(start_positions):
                    if end > start:
                        return start, end
            return -1, -1
        
        return last_start, last_end
    
    def _build_no_think_input(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        构建移除推理过程的输入（用于 Coherence Counterfactual）
        
        策略：文本替换后重新编码整个序列
        
        注意：由于 tokenizer 边界合并行为，两个版本的 answer token ids 可能不完全相同。
        但 answer **文本内容** 完全相同，后续计算时会分别找锚点位置来对齐。
        
        原始：... <think>长推理内容</think><answer>内容</answer>
        结果：... <think></think><answer>内容</answer>（文本内容相同）
        """
        batch_size = input_ids.size(0)
        device = input_ids.device
        
        new_input_ids_list = []
        new_attention_mask_list = []
        
        for b in range(batch_size):
            ids = input_ids[b]
            mask = attention_mask[b]
            
            # 1. Decode 成文本
            text = self.tokenizer.decode(ids.tolist(), skip_special_tokens=False)
            
            # 2. 用正则表达式替换最后一个 <think>...</think> 为 <think></think>
            pattern = r'<think>.*?</think>'
            matches = list(re.finditer(pattern, text, flags=re.DOTALL))
            
            if matches:
                # 替换最后一个匹配
                last_match = matches[-1]
                new_text = text[:last_match.start()] + '<think></think>' + text[last_match.end():]
            else:
                new_text = text
            
            # 3. 检查是否有替换发生
            if new_text == text:
                new_input_ids_list.append(ids)
                new_attention_mask_list.append(mask)
                continue
            
            # 4. Encode 回 token ids
            new_ids = self.tokenizer.encode(new_text, add_special_tokens=False, return_tensors="pt")[0]
            new_ids = new_ids.to(device=device, dtype=ids.dtype)
            
            new_mask = torch.ones(len(new_ids), dtype=mask.dtype, device=device)
            
            new_input_ids_list.append(new_ids)
            new_attention_mask_list.append(new_mask)
        
        # Padding
        max_len = max(ids.size(0) for ids in new_input_ids_list)
        pad_token_id = self.tokenizer.pad_token_id or 0
        
        padded_input_ids = torch.full(
            (batch_size, max_len), pad_token_id, dtype=input_ids.dtype, device=device
        )
        padded_attention_mask = torch.zeros(
            (batch_size, max_len), dtype=attention_mask.dtype, device=device
        )
        
        for b, (ids, mask) in enumerate(zip(new_input_ids_list, new_attention_mask_list)):
            # 左侧 padding
            start = max_len - ids.size(0)
            padded_input_ids[b, start:] = ids
            padded_attention_mask[b, start:] = mask
        
        return padded_input_ids, padded_attention_mask
    
    def _get_answer_logits(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        multimodal_inputs: Dict[str, torch.Tensor],
        answer_start_positions: List[int],
        answer_end_positions: List[int],
    ) -> torch.Tensor:
        """获取 answer 部分的 logits"""
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **multimodal_inputs
            )
            logits = outputs.logits
        
        batch_size = logits.size(0)
        max_answer_len = max(max(e - s, 1) for s, e in zip(answer_start_positions, answer_end_positions))
        vocab_size = logits.size(-1)
        device = logits.device
        
        answer_logits = torch.zeros(batch_size, max_answer_len, vocab_size, device=device)
        
        for b in range(batch_size):
            start = answer_start_positions[b]
            end = answer_end_positions[b]
            length = end - start
            
            if length > 0 and start >= 0:
                logits_start = max(0, start - 1)
                logits_end = end - 1
                actual_len = logits_end - logits_start
                
                if actual_len > 0:
                    answer_logits[b, :actual_len] = logits[b, logits_start:logits_end]
        
        return answer_logits
    
    def _compute_word_score_at_position(
        self,
        logit: torch.Tensor,
        wheel_to_l1: Dict[str, set],
    ) -> float:
        """
        [Category-level] S(word) = average log-prob of the word's L1 category across wheels.

        Sums probabilities of ALL safe tokens in the L1 category (e.g. all Joy-family tokens).

        Args:
            logit: (1, vocab_size) logit at a single position
            wheel_to_l1: {wheel_name: {l1_category}} mapping for the target word
        """
        scores = []
        for wheel_name, l1_set in wheel_to_l1.items():
            for l1 in l1_set:
                score = self.scorer.compute_wheel_l1_score(logit, wheel_name, l1)
                if score.numel() > 0 and score.item() > -50.0:
                    scores.append(score.item())
        if scores:
            return sum(scores) / len(scores)
        return 0.0

    def _compute_word_token_score_at_position(
        self,
        logit: torch.Tensor,
        word: str,
    ) -> float:
        """
        [Word-level] S(word) = log-prob of this specific word's first-token variants only.

        Only considers the token IDs that correspond to this exact word (e.g. for "excitement",
        only the token IDs of "excit" / " excit" etc.), NOT the entire L1 category.

        Args:
            logit: (1, vocab_size) logit at a single position
            word: the specific emotion word to score
        """
        token_ids = self.token_map._get_first_token_variants(word)
        if not token_ids:
            return 0.0
        device = logit.device
        token_tensor = torch.tensor(list(token_ids), dtype=torch.long, device=device)
        probs = F.softmax(logit, dim=-1)
        word_prob = probs[:, token_tensor].sum(dim=-1)
        score = torch.log(word_prob + 1e-10).item()
        if score < -50.0:
            return 0.0
        return score

    def _classify_predicted_word(
        self,
        word: str,
        gt_wheel_to_l1: Dict[str, set],
    ) -> bool:
        """Check if a predicted word is TP (matches any GT L1 in any wheel)."""
        pred_wheel_to_l1 = self.token_map.find_gt_in_wheels([word])
        if not pred_wheel_to_l1:
            return False
        for wheel, pred_l1s in pred_wheel_to_l1.items():
            if wheel in gt_wheel_to_l1:
                if pred_l1s & gt_wheel_to_l1[wheel]:
                    return True
        return False

    def compute_micro_rewards(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        multimodal_inputs: Dict[str, torch.Tensor],
        gt_categories_list: List[List[str]],
        score_mode: str = "word",
    ) -> Dict[str, torch.Tensor]:
        """
        Compute micro-level logit confidence rewards.

        For each generated emotion word in the answer:
        - TP (hits GT):  R_recall    = S(word)^{with-think} - S(word)^{no-think}
        - FP (not GT):
                         R_precision = S(word)^{no-think} - S(word)^{with-think}

        Two forward passes: full context (with-think) and no-think counterfactual.
        Reuses existing _build_no_think_input / _get_answer_logits infrastructure.

        Args:
            score_mode: "word" = log-prob of the specific word's tokens only (default);
                        "category" = log-prob of the entire L1 category's safe tokens.

        Returns:
            {
                "micro_recall":    (batch_size,),
                "micro_precision": (batch_size,),
                "micro_tp_count":  (batch_size,),
                "micro_fp_count":  (batch_size,),
            }
        """
        batch_size = input_ids.size(0)
        device = input_ids.device

        micro_recall = torch.zeros(batch_size, device=device)
        micro_precision = torch.zeros(batch_size, device=device)
        micro_tp_count = torch.zeros(batch_size, device=device)
        micro_fp_count = torch.zeros(batch_size, device=device)

        # --- Step 1: Find answer regions (with-think) ---
        answer_starts = []
        answer_ends = []
        answer_ids_list = []
        for b in range(batch_size):
            start, end = self._extract_answer_region(input_ids[b])
            answer_starts.append(start)
            answer_ends.append(end)
            if start >= 0 and end > start:
                answer_ids_list.append(input_ids[b, start:end])
            else:
                answer_ids_list.append(torch.tensor([], dtype=input_ids.dtype, device=device))

        # --- Step 2: Forward A – full context ---
        logits_A = self._get_answer_logits(
            model, input_ids, attention_mask, multimodal_inputs,
            answer_starts, answer_ends,
        )

        # --- Step 3: Forward C – no-think counterfactual ---
        try:
            no_think_ids, no_think_mask = self._build_no_think_input(input_ids, attention_mask)
        except Exception as e:
            print(f"[MicroReward WARNING] _build_no_think_input failed: {e}")
            return {"micro_recall": micro_recall, "micro_precision": micro_precision,
                    "micro_tp_count": micro_tp_count, "micro_fp_count": micro_fp_count}

        no_think_starts = []
        no_think_ends = []
        no_think_answer_ids_list: List[List[int]] = []
        for b in range(batch_size):
            start, end = self._extract_answer_region(no_think_ids[b])
            no_think_starts.append(start)
            no_think_ends.append(end)
            if start >= 0 and end > start:
                ids_raw = no_think_ids[b, start:end].tolist()
                pad_id = self.tokenizer.pad_token_id or 0
                ids_raw = [t for t in ids_raw if t != pad_id]
            else:
                ids_raw = []
            no_think_answer_ids_list.append(ids_raw)

        try:
            logits_C = self._get_answer_logits(
                model, no_think_ids, no_think_mask, multimodal_inputs,
                no_think_starts, no_think_ends,
            )
        except Exception as e:
            print(f"[MicroReward WARNING] no-think forward failed: {e}")
            return {"micro_recall": micro_recall, "micro_precision": micro_precision,
                    "micro_tp_count": micro_tp_count, "micro_fp_count": micro_fp_count}

        # --- Step 4: Per-sample micro reward computation ---
        for b in range(batch_size):
            answer_ids = answer_ids_list[b]
            gt_words = gt_categories_list[b]
            if len(answer_ids) == 0 or len(gt_words) == 0:
                continue

            answer_ids_no = no_think_answer_ids_list[b]
            if len(answer_ids_no) == 0:
                continue

            # Parse predicted emotion words from answer text
            answer_text = self.tokenizer.decode(answer_ids.tolist(), skip_special_tokens=False)
            predicted_words = [w.strip() for w in answer_text.split(',') if w.strip()]
            if not predicted_words:
                continue

            # Build anchor masks
            actual_len_with = len(answer_ids)
            anchor_mask_with = self.token_map.build_anchor_mask(answer_ids)
            anchor_pos_with = (anchor_mask_with == 1).nonzero(as_tuple=True)[0].tolist()

            no_think_tensor = torch.tensor(answer_ids_no, device=device)
            actual_len_no = len(answer_ids_no)
            anchor_mask_no = self.token_map.build_anchor_mask(no_think_tensor)
            anchor_pos_no = (anchor_mask_no == 1).nonzero(as_tuple=True)[0].tolist()

            # Pair anchor positions with predicted words
            num_words = min(len(predicted_words), len(anchor_pos_with), len(anchor_pos_no))
            if num_words == 0:
                continue

            gt_wheel_to_l1 = self.token_map.find_gt_in_wheels(gt_words)

            tp_gains: List[float] = []
            fp_gains: List[float] = []

            for i in range(num_words):
                word = predicted_words[i]
                word_lower = word.lower().strip()
                pos_w = anchor_pos_with[i]
                pos_n = anchor_pos_no[i]

                # Bounds check
                if pos_w >= actual_len_with or pos_n >= actual_len_no:
                    continue

                # Find which wheel/L1 this predicted word maps to
                word_wheel_to_l1 = self.token_map.find_gt_in_wheels([word_lower])
                if not word_wheel_to_l1:
                    continue

                # S(word) under both conditions
                logit_with = logits_A[b, pos_w:pos_w + 1]
                logit_no = logits_C[b, pos_n:pos_n + 1]

                if score_mode == "word":
                    s_with = self._compute_word_token_score_at_position(logit_with, word_lower)
                    s_no = self._compute_word_token_score_at_position(logit_no, word_lower)
                else:
                    s_with = self._compute_word_score_at_position(logit_with, word_wheel_to_l1)
                    s_no = self._compute_word_score_at_position(logit_no, word_wheel_to_l1)

                is_tp = self._classify_predicted_word(word_lower, gt_wheel_to_l1)
                delta = s_with - s_no

                if is_tp:
                    tp_gains.append(delta)
                else:
                    fp_gains.append(-delta)

            if tp_gains:
                micro_recall[b] = sum(tp_gains) / len(tp_gains)
                micro_tp_count[b] = float(len(tp_gains))
            if fp_gains:
                micro_precision[b] = sum(fp_gains) / len(fp_gains)
                micro_fp_count[b] = float(len(fp_gains))

        # NaN guard
        for name, tensor in [("micro_recall", micro_recall), ("micro_precision", micro_precision)]:
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                bad = (torch.isnan(tensor) | torch.isinf(tensor)).sum().item()
                print(f"[MicroReward NaN Guard] {name}: {bad} NaN/Inf → 0")
                tensor.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

        return {
            "micro_recall": micro_recall,
            "micro_precision": micro_precision,
            "micro_tp_count": micro_tp_count,
            "micro_fp_count": micro_fp_count,
        }


def create_logit_reward_computer(
    tokenizer,
    emotion_wheel_root: Optional[str] = None,
    config: Optional[LogitRewardConfig] = None,
) -> LogitRewardComputer:
    """
    工厂函数：创建 LogitRewardComputer
    
    Args:
        tokenizer: HuggingFace tokenizer
        emotion_wheel_root: 情绪轮数据路径（可选，有默认值）
        config: 配置对象
    
    Returns:
        LogitRewardComputer 实例
    """
    config = config or LogitRewardConfig()
    
    # 确定缓存路径
    cache_path = config.cache_path
    if cache_path is None:
        # 使用默认缓存路径
        default_cache = os.path.join(
            os.path.dirname(__file__),
            "emotion_token_map_cache.json"
        )
        if os.path.exists(default_cache):
            cache_path = default_cache
    
    # 创建 Token 映射表
    token_map = create_emotion_token_map(
        tokenizer=tokenizer,
        emotion_wheel_root=emotion_wheel_root,
        mapping_depth=config.mapping_depth,
        cache_path=cache_path,
    )
    
    return LogitRewardComputer(
        token_map=token_map,
        config=config,
        tokenizer=tokenizer,
    )
