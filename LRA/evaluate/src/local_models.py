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
        image,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        do_sample: bool = True,
        top_p: float = 0.9,
    ) -> str:
        """生成响应。

        一致性检测时使用固定 temperature/top_p，并通过 do_sample=True
        对同一输入进行独立随机采样。
        """
        
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, Image.Image):
            image = image.convert('RGB')
        
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        inputs = self.processor.apply_chat_template(
            conversation,
            padding=True,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device, dtype=torch.bfloat16)
        
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.processor.tokenizer.pad_token_id,
            "eos_token_id": self.processor.tokenizer.eos_token_id,
        }

        # Transformers 在 greedy decoding 下不应传 temperature/top_p。
        if do_sample:
            if temperature <= 0:
                raise ValueError("temperature must be > 0 when do_sample=True")
            generation_kwargs["temperature"] = float(temperature)
            generation_kwargs["top_p"] = float(top_p)

        with torch.inference_mode():
            generate_ids = self.model.generate(
                **inputs,
                **generation_kwargs,
            )
        
        decoded_output = self.processor.decode(
            generate_ids[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        
        return decoded_output.strip()
    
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
        consistency_temperature: float = 0.7,
        consistency_top_p: float = 0.9,
        **kwargs
    ) -> Any:
        """处理消息，并可执行 LRA 独立自一致性检测。

        指标定义：
        - hallucination_rate：多次采样中判为幻觉的比例；
        - consistency_score：多数类别所占比例，不论多数类别是幻觉还是无幻觉；
        - majority_prediction：多数决策，1=hallucination，0=no_hallucination。
        """

        image = None
        user_text = ""

        for msg in messages:
            if msg["role"] == "user":
                for content in msg["content"]:
                    if content["type"] == "image_url":
                        base64_str = content["image_url"]["url"].split(",")[1]
                        image_data = base64.b64decode(base64_str)
                        image = Image.open(BytesIO(image_data)).convert("RGB")
                    elif content["type"] == "text":
                        user_text = content["text"]

        if image is None:
            raise ValueError("Missing image in messages")

        original_response = self._extract_original_response(user_text)
        logger.info(f"Original: {original_response}")

        if enable_consistency and num_consistency_samples > 1:
            if consistency_temperature <= 0:
                raise ValueError("consistency_temperature must be > 0")
            if not 0 < consistency_top_p <= 1:
                raise ValueError("consistency_top_p must be in (0, 1]")

            logger.info(
                "Consistency mode: samples=%s, temperature=%s, top_p=%s",
                num_consistency_samples,
                consistency_temperature,
                consistency_top_p,
            )

            all_tagged_outputs = []
            sample_predictions = []
            detection_prompt = self._build_detection_prompt(original_response)

            for i in range(num_consistency_samples):
                logger.info(
                    "Consistency sample %s/%s",
                    i + 1,
                    num_consistency_samples,
                )
                response_text = self.generate_response(
                    image=image,
                    prompt=detection_prompt,
                    max_new_tokens=512,
                    temperature=consistency_temperature,
                    do_sample=True,
                    top_p=consistency_top_p,
                )
                tagged_output = self._extract_hallucinated_part(
                    response_text,
                    original_response,
                )
                has_hallucination = int(
                    "<hallucination>" in tagged_output
                    and "</hallucination>" in tagged_output
                )
                all_tagged_outputs.append(tagged_output)
                sample_predictions.append(has_hallucination)

            hallucination_count = sum(sample_predictions)
            no_hallucination_count = (
                num_consistency_samples - hallucination_count
            )
            hallucination_rate = (
                hallucination_count / num_consistency_samples
            )
            no_hallucination_rate = (
                no_hallucination_count / num_consistency_samples
            )
            majority_count = max(
                hallucination_count,
                no_hallucination_count,
            )
            consistency_score = (
                majority_count / num_consistency_samples
            )

            # 奇数采样时不会平票；偶数平票时保守地判为 hallucination。
            majority_prediction = int(
                hallucination_count >= no_hallucination_count
            )
            majority_label = (
                "hallucination"
                if majority_prediction == 1
                else "no_hallucination"
            )

            # 最终标记结果应来自多数类别，避免少数派输出影响最终决策。
            majority_outputs = [
                output
                for output, prediction in zip(
                    all_tagged_outputs,
                    sample_predictions,
                )
                if prediction == majority_prediction
            ]
            if majority_prediction == 1:
                final_output = self._select_best_tagged_output(
                    majority_outputs,
                    original_response,
                )
            else:
                final_output = original_response

            predictions_text = ",".join(
                str(value) for value in sample_predictions
            )
            consistency_info = (
                "[Consistency Info: "
                f"score={consistency_score:.4f}, "
                f"hallucination_rate={hallucination_rate:.4f}, "
                f"no_hallucination_rate={no_hallucination_rate:.4f}, "
                f"majority_prediction={majority_prediction}, "
                f"majority_label={majority_label}, "
                f"hallucination_count={hallucination_count}, "
                f"no_hallucination_count={no_hallucination_count}, "
                f"samples={num_consistency_samples}, "
                f"temperature={consistency_temperature:.2f}, "
                f"top_p={consistency_top_p:.2f}, "
                f"predictions={predictions_text}]"
            )
        else:
            # 非一致性模式保持原有单次评估流程。
            is_correct = self._should_be_correct(image, original_response)

            if is_correct:
                logger.info("Sentence is CORRECT, outputting without tags")
                final_output = original_response
                majority_prediction = 0
                hallucination_rate = 0.0
            else:
                logger.info(
                    "Sentence has HALLUCINATION, finding hallucinated parts"
                )
                detection_prompt = self._build_detection_prompt(original_response)
                response_text = self.generate_response(
                    image=image,
                    prompt=detection_prompt,
                    max_new_tokens=512,
                    temperature=0.1,
                    do_sample=True,
                    top_p=0.9,
                )
                final_output = self._extract_hallucinated_part(
                    response_text,
                    original_response,
                )
                majority_prediction = 1
                hallucination_rate = 1.0

                if "<hallucination>" not in final_output:
                    final_output = self._word_level_hallucination_detection(
                        original_response,
                        response_text,
                    )

            # 单次调用不能衡量自一致性，因此避免伪造 consistency score。
            consistency_info = (
                "[Consistency Info: "
                "score=1.0000, "
                f"hallucination_rate={hallucination_rate:.4f}, "
                f"majority_prediction={majority_prediction}, "
                "samples=1, consistency_enabled=false]"
            )

        logger.info(f"Final output: {final_output[:200]}")

        final_response = (
            f"{consistency_info}\n"
            "Here is the response with hallucinated content tagged:\n"
            f"<Tagged_Text>\n{final_output}\n</Tagged_Text>"
        )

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