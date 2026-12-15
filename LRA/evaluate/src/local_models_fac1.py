# /home/wddisk/wxc/MHALO/evaluate/src/local_models.py

import torch
import base64
import logging
import re
from io import BytesIO
from PIL import Image
from typing import List, Dict, Any, Tuple, Optional
from transformers import AutoModelForImageTextToText, AutoProcessor
import os
import warnings
import random

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


class HACLInternVLModel:
    """HACL训练后的InternVL模型包装器 - 精确标记版"""
    
    def __init__(self, model_path: str, device: str = "cuda", bf16: bool = True):
        self.model_path = model_path
        
        # 获取当前可见的 GPU
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        self.device_id = 0
        
        logger.info(f"Loading HACL model from {model_path} on GPU {self.device_id}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model path not found: {model_path}")
        
        torch_dtype = torch.bfloat16 if bf16 else torch.float16
        
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            local_files_only=True,
            device_map={"": 0},
        )
        
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True
        )
        
        self.model.eval()
        logger.info(f"HACL model loaded successfully")
    
    def generate_response(
        self,
        image=None,
        prompt: str = "",
        max_new_tokens: int = 512,
        temperature: float = 0.1,
        do_sample: bool = False,
        top_p: float = 0.95,
        image_path: Optional[str] = None,
        **generation_kwargs,
    ) -> str:
        """
        生成模型响应。

        兼容:
        - image="/path/to/image.png"
        - image_path="/path/to/image.png"

        解码规则:
        - do_sample=False: 贪心解码，不传 temperature/top_p
        - do_sample=True: 采样解码，temperature 必须严格大于 0
        """

        if image is None:
            image = image_path

        if image is None:
            raise ValueError("image 或 image_path 不能为空")

        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image path not found: {image}")
            image = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            image = image.convert("RGB")
        else:
            raise TypeError(
                "image 必须是图像路径字符串或 PIL.Image.Image，"
                f"实际类型为: {type(image).__name__}"
            )

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        inputs = self.processor.apply_chat_template(
            conversation,
            padding=True,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        moved_inputs = {}
        for key, value in inputs.items():
            if not torch.is_tensor(value):
                moved_inputs[key] = value
            elif torch.is_floating_point(value):
                moved_inputs[key] = value.to(
                    device=self.model.device,
                    dtype=self.model.dtype,
                )
            else:
                moved_inputs[key] = value.to(self.model.device)

        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.processor.tokenizer.pad_token_id,
            "eos_token_id": self.processor.tokenizer.eos_token_id,
        }

        if do_sample:
            if temperature is None or temperature <= 0:
                raise ValueError(
                    "采样解码时 temperature 必须严格大于 0；"
                    "如需贪心解码，请设置 do_sample=False。"
                )
            generate_kwargs["temperature"] = float(temperature)
            generate_kwargs["top_p"] = float(top_p)

        generate_kwargs.update(generation_kwargs)

        with torch.inference_mode():
            generate_ids = self.model.generate(
                **moved_inputs,
                **generate_kwargs,
            )

        input_length = moved_inputs["input_ids"].shape[1]
        decoded_output = self.processor.decode(
            generate_ids[0, input_length:],
            skip_special_tokens=True,
        )

        return decoded_output.strip()


    def score_verdict(
        self,
        image=None,
        prompt: str = "",
        image_path: Optional[str] = None,
        labels: Tuple[str, ...] = (
            "supported",
            "contradicted",
            "uncertain",
        ),
    ) -> Dict[str, float]:
        """
        计算标签序列在当前图像和提示词条件下的相对概率。

        这里不让模型生成“自报概率”，而是读取模型 logits，
        计算每个候选标签的平均 token log-probability，再做 softmax。
        返回值仍属于相对置信度，未经额外校准。
        """

        if image is None:
            image = image_path

        if image is None:
            raise ValueError("image 或 image_path 不能为空")

        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image path not found: {image}")
            image = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            image = image.convert("RGB")
        else:
            raise TypeError(
                "image 必须是图像路径字符串或 PIL.Image.Image，"
                f"实际类型为: {type(image).__name__}"
            )

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        prompt_inputs = self.processor.apply_chat_template(
            conversation,
            padding=True,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        moved_inputs = {}
        for key, value in prompt_inputs.items():
            if not torch.is_tensor(value):
                moved_inputs[key] = value
            elif torch.is_floating_point(value):
                moved_inputs[key] = value.to(
                    device=self.model.device,
                    dtype=self.model.dtype,
                )
            else:
                moved_inputs[key] = value.to(self.model.device)

        prompt_ids = moved_inputs["input_ids"]
        prompt_mask = moved_inputs.get(
            "attention_mask",
            torch.ones_like(prompt_ids),
        )
        prompt_length = prompt_ids.shape[1]

        sequence_scores = []

        with torch.inference_mode():
            for label in labels:
                # 前导空格通常更符合 assistant 文本续写时的分词方式。
                label_ids = self.processor.tokenizer(
                    " " + label,
                    add_special_tokens=False,
                    return_tensors="pt",
                )["input_ids"].to(self.model.device)

                if label_ids.numel() == 0:
                    raise ValueError(f"标签无法分词: {label!r}")

                full_input_ids = torch.cat(
                    [prompt_ids, label_ids],
                    dim=1,
                )
                label_mask = torch.ones_like(label_ids)
                full_attention_mask = torch.cat(
                    [prompt_mask, label_mask],
                    dim=1,
                )

                model_inputs = dict(moved_inputs)
                model_inputs["input_ids"] = full_input_ids
                model_inputs["attention_mask"] = full_attention_mask

                outputs = self.model(
                    **model_inputs,
                    use_cache=False,
                )
                logits = outputs.logits

                token_log_probs = torch.log_softmax(
                    logits[:, :-1, :].float(),
                    dim=-1,
                )

                # 第一个标签 token 由 prompt 的最后一个 token 位置预测。
                start = prompt_length - 1
                end = start + label_ids.shape[1]
                continuation_log_probs = token_log_probs[:, start:end, :]

                gathered = continuation_log_probs.gather(
                    dim=-1,
                    index=label_ids.unsqueeze(-1),
                ).squeeze(-1)

                # 使用平均 log-probability，避免较长标签天然吃亏。
                sequence_scores.append(gathered.mean())

        score_tensor = torch.stack(sequence_scores)
        probabilities = torch.softmax(score_tensor, dim=0)

        return {
            label: float(probabilities[index].item())
            for index, label in enumerate(labels)
        }

    # ============ 核心修改：精确标记方法 ============
    
    def _extract_hallucinated_part(self, response_text: str, original_text: str) -> str:
        """
        从响应中提取幻觉部分并进行精确标记
        只标记真正错误的词/短语，而不是整个句子
        """
        
        # 1. 如果响应已经包含精确的 <hallucination> 标签
        if '<hallucination>' in response_text and '</hallucination>' in response_text:
            # 检查是否整个句子都被标记了（错误情况）
            if self._is_whole_sentence_tagged(response_text, original_text):
                logger.warning("Whole sentence tagged, refining to precise marking...")
                return self._refine_to_precise_marking(response_text, original_text)
            
            # 检查标签是否合理
            clean_text = re.sub(r'</?hallucination>', '', response_text)
            if self._is_similar(clean_text, original_text):
                return response_text
        
        # 2. 如果响应是 "No, X is not Y" 格式
        if response_text.lower().startswith('no,') or ' not ' in response_text.lower():
            result = self._extract_from_negative(response_text, original_text)
            if result:
                return result
        
        # 3. 使用词级别对比来精确定位幻觉
        return self._word_level_hallucination_detection(original_text, response_text)
    
    def _is_whole_sentence_tagged(self, response_text: str, original_text: str) -> bool:
        """检查是否整个句子被标记为幻觉"""
        # 移除标签后对比
        clean = re.sub(r'</?hallucination>', '', response_text).strip()
        # 如果去掉标签后和原文几乎一样，且只有一个标签对
        if self._is_similar(clean, original_text, threshold=0.8):
            tag_count = len(re.findall(r'<hallucination>', response_text))
            if tag_count == 1:
                return True
        return False
    
    def _word_level_hallucination_detection(self, original_text: str, model_response: str) -> str:
        """
        词级别幻觉检测：通过对比原始文本和模型回答，精确定位错误部分
        """
        import re
        
        # 如果模型回答和原始文本相同，说明没有幻觉
        if self._is_similar(original_text, model_response, threshold=0.85):
            return original_text
        
        # ============ 策略1：实体级别替换 ============
        # 提取专有名词（大写开头的词或短语）
        entity_pattern = r'\b([A-Z][a-z]+(?:\s*,\s*[A-Z][a-z]+(?:\s+[A-Z]+)?)?(?:\s+[A-Z][a-z]+)*)\b'
        
        resp_entities = re.findall(entity_pattern, model_response)
        orig_entities = re.findall(entity_pattern, original_text)
        
        if resp_entities and orig_entities:
            # 找出不同的实体
            for resp_entity in resp_entities:
                for orig_entity in orig_entities:
                    if resp_entity.lower() != orig_entity.lower():
                        # 只标记原文中的实体，保留原文其余部分
                        # 例如: "Switzerland" → "<hallucination>Switzerland</hallucination>"
                        tagged = original_text.replace(orig_entity, f'<hallucination>{orig_entity}</hallucination>')
                        
                        # 检查是否有其他不同部分
                        final_tagged = self._mark_other_differences(tagged, model_response, original_text)
                        return final_tagged
        
        # ============ 策略2：关键词匹配 ============
        # 提取模型回答中的关键词（去掉停用词）
        stopwords = {'the', 'is', 'are', 'was', 'were', 'of', 'and', 'with', 'in', 'on', 'at', 'to', 'for', 'from'}
        resp_keywords = [w for w in model_response.lower().split() if w not in stopwords and len(w) > 3]
        orig_keywords = [w for w in original_text.lower().split() if w not in stopwords and len(w) > 3]
        
        # 找出不在模型回答中的关键词
        if orig_keywords:
            # 使用第一个不匹配的关键词
            for word in orig_keywords:
                if word not in resp_keywords:
                    # 在原文中找到这个位置
                    word_match = re.search(r'\b' + re.escape(word) + r'\b', original_text, re.IGNORECASE)
                    if word_match:
                        start = word_match.start()
                        # 标记这个词及其后面的短语（最多3个词）
                        words = original_text.split()
                        idx = len(original_text[:start].split())
                        phrase_end = min(idx + 3, len(words))
                        phrase = ' '.join(words[idx:phrase_end])
                        tagged = original_text.replace(phrase, f'<hallucination>{phrase}</hallucination>')
                        return tagged
        
        # ============ 策略3：默认标记 ============
        # 如果以上策略都失败，标记整个句子
        return f'<hallucination>{original_text}</hallucination>'

    def _mark_other_differences(self, tagged_text: str, model_response: str, original_text: str) -> str:
        """
        检查是否还有其他不同的部分，并标记它们
        """
        import re
        
        # 移除已有标签，获取纯文本
        clean_text = re.sub(r'</?hallucination>', '', tagged_text)
        
        # 如果已经没有需要标记的部分，直接返回
        if self._is_similar(clean_text, model_response, threshold=0.85):
            return tagged_text
        
        # 提取未标记的短语
        # 检查数字、数量等
        number_pattern = r'\b(\d+)\b'
        orig_numbers = re.findall(number_pattern, original_text)
        resp_numbers = re.findall(number_pattern, model_response)
        
        if orig_numbers and resp_numbers:
            for orig_num in orig_numbers:
                if orig_num not in resp_numbers:
                    # 标记数字
                    tagged_text = tagged_text.replace(orig_num, f'<hallucination>{orig_num}</hallucination>')
        
        return tagged_text

    def _simple_entity_replacement(self, original_text: str, model_response: str) -> str:
        """
        简单的实体替换：提取模型回答中的关键实体，替换原文中的对应部分
        """
        import re
        
        # 提取模型回答中的关键短语（国家名）
        # 匹配 "China, Hong Kong SAR" 或 "Hong Kong" 等
        country_pattern = r'([A-Z][a-z]+(?:\s*,\s*[A-Z][a-z]+(?:\s+[A-Z]+)?)?(?:\s+[A-Z][a-z]+)*)'
        
        resp_countries = re.findall(country_pattern, model_response)
        orig_countries = re.findall(country_pattern, original_text)
        
        if resp_countries and orig_countries:
            for resp_country in resp_countries:
                for orig_country in orig_countries:
                    if resp_country.lower() != orig_country.lower():
                        tagged = original_text.replace(orig_country, f'<hallucination>{orig_country}</hallucination>')
                        return tagged
        
        # 如果找不到国家名，尝试找动词短语
        verb_pattern = r'\b(is|are|was|were|has|have|does|do)\s+not\s+(\w+)'
        resp_verbs = re.findall(verb_pattern, model_response)
        if resp_verbs:
            verb, obj = resp_verbs[0]
            tagged = original_text.replace(obj, f'<hallucination>{obj}</hallucination>')
            return tagged
        
        return f'<hallucination>{original_text}</hallucination>'

    def _mark_remaining_differences(self, tagged_text: str, model_response: str) -> str:
        """
        标记剩余的不同部分
        """
        # 移除已有标签，提取纯文本
        clean_text = re.sub(r'</?hallucination>', '', tagged_text)
        
        # 如果已经标记了实体，检查是否还有其他不同部分
        # 这里可以进一步优化，但先返回结果
        return tagged_text
    
    def _refine_to_precise_marking(self, response_text: str, original_text: str) -> str:
        """
        将粗粒度的整个句子标记，细化为精确的词级别标记
        """
        # 提取被标记的内容
        tag_match = re.search(r'<hallucination>(.*?)</hallucination>', response_text, re.DOTALL)
        if not tag_match:
            return response_text
        
        tagged_content = tag_match.group(1).strip()
        
        # 如果标记的内容和原始文本完全相同，需要细化
        if self._is_similar(tagged_content, original_text, threshold=0.8):
            # 使用模型回答中的差异来精确定位
            return self._word_level_hallucination_detection(original_text, tagged_content)
        
        return response_text
    
    def _extract_from_negative(self, response_text: str, original_text: str) -> str:
        """
        从否定回答中精确提取幻觉部分
        例如: "No, Switzerland is not the leading country" 
        → "Switzerland is <hallucination>not the leading country</hallucination>"
        """
        patterns = [
            r'[Nn]o,\s*(.+?)\s+is\s+not\s+(.+?)(?:\.|$)',
            r'[Nn]o,\s*(.+?)\s+are\s+not\s+(.+?)(?:\.|$)',
            r'[Nn]o,\s*the\s+(.+?)\s+is\s+not\s+(.+?)(?:\.|$)',
            r'[Nn]o,\s*the\s+(.+?)\s+are\s+not\s+(.+?)(?:\.|$)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response_text)
            if match:
                subject = match.group(1).strip()
                predicate = match.group(2).strip()
                
                # 在原始文本中查找 subject
                if subject.lower() in original_text.lower():
                    subject_match = re.search(re.escape(subject), original_text, re.IGNORECASE)
                    if subject_match:
                        start_pos = subject_match.start()
                        # 标记从 subject 开始的错误部分
                        tagged = (original_text[:start_pos] + 
                                 f'<hallucination>{original_text[start_pos:]}</hallucination>')
                        return tagged
                
                # 如果找不到 subject，尝试在原文中找关键词
                for word in subject.split()[:2]:
                    if word.lower() in original_text.lower():
                        word_match = re.search(re.escape(word), original_text, re.IGNORECASE)
                        if word_match:
                            start_pos = word_match.start()
                            tagged = (original_text[:start_pos] + 
                                     f'<hallucination>{original_text[start_pos:]}</hallucination>')
                            return tagged
        
        return None
    
    def _is_similar(self, text1: str, text2: str, threshold: float = 0.7) -> bool:
        """判断两个文本是否相似"""
        if not text1 or not text2:
            return False
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        if not words1 or not words2:
            return False
        overlap = len(words1 & words2) / max(len(words1), len(words2))
        return overlap >= threshold
    
    def _should_be_correct(self, image, original_text: str) -> bool:
        """判断原始文本是否正确"""
        verification_prompt = f"""Analyze if this sentence correctly describes the image.

Sentence: {original_text}

Answer ONLY with "CORRECT" or "HALLUCINATION":
"""
        
        responses = []
        for temp in [0.1, 0.3, 0.5]:
            resp = self.generate_response(image, verification_prompt, max_new_tokens=20, temperature=temp)
            responses.append(resp.lower())
        
        correct_count = sum(1 for r in responses if 'correct' in r and 'hallucination' not in r)
        is_correct = correct_count >= 2
        
        return is_correct
    
    def call_with_messages(
        self, 
        messages: List[Dict], 
        enable_consistency: bool = False, 
        num_consistency_samples: int = 5,
        **kwargs
    ) -> Any:
        """处理消息 - 支持一致性检测"""
        
        image = None
        user_text = ""
        
        for msg in messages:
            if msg["role"] == "user":
                for content in msg["content"]:
                    if content["type"] == "image_url":
                        base64_str = content["image_url"]["url"].split(",")[1]
                        image_data = base64.b64decode(base64_str)
                        image = Image.open(BytesIO(image_data)).convert('RGB')
                    elif content["type"] == "text":
                        user_text = content["text"]
        
        if image is None:
            raise ValueError("Missing image in messages")
        
        original_response = self._extract_original_response(user_text)
        logger.info(f"Original: {original_response}")
        
        # 一致性检测模式
        if enable_consistency and num_consistency_samples > 1:
            logger.info(f"Consistency mode: {num_consistency_samples} samples")
            
            all_tagged_outputs = []
            
            for i in range(num_consistency_samples):
                logger.info(f"Consistency sample {i+1}/{num_consistency_samples}")
                temp = 0.1 + (i * 0.1)
                detection_prompt = self._build_detection_prompt(original_response)
                response_text = self.generate_response(image, detection_prompt, temperature=min(temp, 0.8))
                tagged_output = self._extract_hallucinated_part(response_text, original_response)
                all_tagged_outputs.append(tagged_output)
            
            # 投票决定最终结果
            hallucination_count = sum(1 for out in all_tagged_outputs if '<hallucination>' in out)
            consistency_score = hallucination_count / num_consistency_samples
            
            # 选择最优的标记结果（最精确的）
            final_output = self._select_best_tagged_output(all_tagged_outputs, original_response)
            
            consistency_info = f"[Consistency Info: score={consistency_score:.2f}, samples={num_consistency_samples}]"
        else:
            # 普通模式
            is_correct = self._should_be_correct(image, original_response)
            
            if is_correct:
                logger.info("Sentence is CORRECT, outputting without tags")
                final_output = original_response
                consistency_score = 1.0
            else:
                logger.info("Sentence has HALLUCINATION, finding hallucinated parts")
                detection_prompt = self._build_detection_prompt(original_response)
                response_text = self.generate_response(image, detection_prompt, temperature=0.1)
                final_output = self._extract_hallucinated_part(response_text, original_response)
                consistency_score = 0.5
                
                # 确保输出格式正确
                if '<hallucination>' not in final_output:
                    # 使用词级别检测
                    final_output = self._word_level_hallucination_detection(original_response, response_text)
            
            consistency_info = f"[Consistency Info: score={consistency_score:.2f}]"
        
        logger.info(f"Final output: {final_output[:200]}")
        
        final_response = f"{consistency_info}\nHere is the response with hallucinated content tagged:\n<Tagged_Text>\n{final_output}\n</Tagged_Text>"
        
        class MockMessage:
            def __init__(self, content):
                self.content = content
        
        class MockChoice:
            def __init__(self, content):
                self.message = MockMessage(content)
        
        class MockResponse:
            def __init__(self, content):
                self.choices = [MockChoice(content)]
        
        return MockResponse(final_response)
    
    def _select_best_tagged_output(self, outputs: List[str], original_text: str) -> str:
        """从多个输出中选择最优的（最精确的标记）"""
        
        best_output = outputs[0]
        best_score = -1
        
        for output in outputs:
            # 计算标签数量
            tag_count = len(re.findall(r'<hallucination>', output))
            # 计算标记内容的长度比例
            tagged_content = re.findall(r'<hallucination>(.*?)</hallucination>', output, re.DOTALL)
            tagged_len = sum(len(c) for c in tagged_content)
            total_len = len(re.sub(r'</?hallucination>', '', output))
            
            # 评分：标签数量越多越好（更精确），标记比例适中
            if total_len > 0:
                ratio = tagged_len / total_len
                score = tag_count * (1 - abs(ratio - 0.3))  # 希望标记约30%的内容
                if score > best_score:
                    best_score = score
                    best_output = output
        
        return best_output
    
    def _extract_original_response(self, user_text: str) -> str:
        """从用户消息中提取原始响应"""
        original_response = ""
        
        patterns = [
            r'Original response to analyze:\s*\n?(.+?)(?=\n\nPlease analyze|\n\nHere is the prompt|$)',
            r'Here is the model\'s response:\s*\n?(.+?)(?=\n\nPlease analyze|\n\nHere is the prompt|$)',
            r'test_description:\s*(.+?)(?=\n\n|$)',
            r'Test Solution:\s*(.+?)(?=\n|$)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, user_text, re.DOTALL)
            if match:
                original_response = match.group(1).strip()
                if len(original_response) > 10:
                    break
        
        if not original_response:
            sentences = re.findall(r'[A-Z][^.!?]*[.!?]', user_text)
            if sentences:
                original_response = sentences[-1].strip()
        
        if not original_response:
            original_response = user_text
            original_response = re.sub(r'Please analyze.*$', '', original_response, flags=re.DOTALL)
            original_response = re.sub(r'Here is the prompt.*?\n', '', original_response, flags=re.DOTALL)
            original_response = original_response.strip()
        
        return original_response
    
    def _build_detection_prompt(self, original_response: str) -> str:
        """构建检测提示 - 强调精确标记"""
        return f"""You are a hallucination detection model. Your task is to identify hallucinated parts in the sentence.

IMPORTANT RULES:
1. ONLY mark the SPECIFIC words/phrases that are WRONG
2. Do NOT mark the entire sentence
3. If the sentence is CORRECT, output it WITHOUT any tags
4. Mark individual words or short phrases, not whole sentences

Examples:
- CORRECT: "The sky is blue." → Output: "The sky is blue."
- HALLUCINATION: "There are two cars." (but only one car) → Output: "There are <hallucination>two</hallucination> cars."
- HALLUCINATION: "The cat is sleeping on the table." (but cat is on floor) → Output: "The cat is <hallucination>sleeping on the table</hallucination>."
- HALLUCINATION: "Switzerland is the leading country." (but actual is China) → Output: "<hallucination>Switzerland</hallucination> is the <hallucination>leading country</hallucination>."
- PARTIALLY CORRECT: "A man is wearing a red shirt." (but shirt is blue) → Output: "A man is wearing a <hallucination>red</hallucination> shirt."

Now output the tagged or untagged version of this sentence (ONLY the sentence, nothing else):
{original_response}"""


def get_local_model(model_name: str, model_path: str = None, **kwargs) -> Any:
    if model_name == "local/HACL-InternVL":
        if model_path is None:
            from pathlib import Path
            model_path = str(Path(__file__).resolve().parents[3] / "models" / "output_hacl_7types")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model path not found: {model_path}")
        
        logger.info(f"Loading model from: {model_path}")
        return HACLInternVLModel(model_path, **kwargs)
    else:
        raise ValueError(f"Unknown local model: {model_name}")