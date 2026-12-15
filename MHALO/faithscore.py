#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Direct visual FAC scoring with an existing HACL-InternVL wrapper.

Meaning of scores:
    fac_score = visual support probability
        1.0 -> candidate answer is strongly supported by the image
        0.0 -> candidate answer strongly contradicts the image

    hallucination_probability = 1.0 - fac_score

The model is loaded only through:
    evaluate.src.local_models.get_local_model(...)
    wrapper.generate_response(...)

Batch input supports JSON list, JSONL, or a dict containing samples/data/items.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


VALID_VERDICTS = {"supported", "contradicted", "uncertain"}
VALID_TYPES = {
    "NONE",
    "OBJ",
    "ATTR",
    "COUNT",
    "REL",
    "OCR",
    "REASON",
    "UNTCAL",
    "OTHER",
}

TYPE_ALIASES = {
    "none": "NONE",
    "object": "OBJ",
    "obj": "OBJ",
    "existence": "OBJ",
    "entity": "OBJ",
    "attribute": "ATTR",
    "attr": "ATTR",
    "property": "ATTR",
    "count": "COUNT",
    "number": "COUNT",
    "quantity": "COUNT",
    "relation": "REL",
    "rel": "REL",
    "spatial": "REL",
    "comparison": "REL",
    "comparative": "REL",
    "ocr": "OCR",
    "text": "OCR",
    "reason": "REASON",
    "reasoning": "REASON",
    "inference": "REASON",
    "untcal": "UNTCAL",
    "uncalibrated": "UNTCAL",
    "overconfidence": "UNTCAL",
    "other": "OTHER",
}


@dataclass
class FACResult:
    fac_score: float
    hallucination_probability: float
    predicted_type: str
    verdict: str
    confidence: float
    reason: str
    candidate_answer: str
    raw_model_output: str
    metadata: Dict[str, Any]


def clamp01(value: Any, default: float = 0.5) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(0.0, min(1.0, number))


class ExistingHACLModel:
    """Compatibility wrapper for evaluate/src/local_models.py."""

    def __init__(
        self,
        model_name: str,
        model_path: Optional[str] = None,
        device: str = "cuda",
    ) -> None:
        self.model_name = model_name
        self.model_path = model_path
        self.device = device
        self.model = self._build_model()

    def _build_model(self) -> Any:
        try:
            from evaluate.src.local_models2_mmh import get_local_model
        except ImportError as exc:
            raise ImportError(
                "无法导入 evaluate.src.local_models.get_local_model。"
                "请从 MHALO 项目根目录运行本脚本。"
            ) from exc

        attempts = []
        if self.model_path:
            attempts.extend(
                [
                    lambda: get_local_model(
                        model_name=self.model_name,
                        model_path=self.model_path,
                        device=self.device,
                    ),
                    lambda: get_local_model(
                        self.model_name,
                        model_path=self.model_path,
                        device=self.device,
                    ),
                    lambda: get_local_model(
                        self.model_name,
                        model_path=self.model_path,
                    ),
                ]
            )

        attempts.extend(
            [
                lambda: get_local_model(
                    model_name=self.model_name,
                    device=self.device,
                ),
                lambda: get_local_model(self.model_name),
            ]
        )

        errors: List[str] = []
        for attempt in attempts:
            try:
                model = attempt()
                if not hasattr(model, "generate_response"):
                    raise AttributeError(
                        "get_local_model 返回对象没有 generate_response()："
                        f"{type(model).__module__}.{type(model).__name__}"
                    )
                return model
            except TypeError as exc:
                errors.append(str(exc))

        raise TypeError(
            "get_local_model 参数与本脚本不兼容。最近错误："
            + " | ".join(errors[-3:])
        )

    @staticmethod
    def build_verification_prompt(
        question: Optional[str],
        candidate_answer: str,
    ) -> str:
        question_text = question.strip() if question else "No separate question provided."

        return f"""You are a strict multimodal fact checker.

Use only evidence directly visible in the image. Evaluate the COMPLETE candidate answer in the context of the question.

Question:
{question_text}

Candidate answer:
{candidate_answer}

Rules:
1. Respect the exact time range, entity, category, unit, quantity, and comparison stated in the question.
2. Ignore evidence outside the requested range. For example, when the question asks about 2001-2010, do not use 2011-2019 to decide the answer.
3. Treat highest versus lowest, most versus least, more versus fewer, before versus after, left versus right, and yes versus no as potentially contradictory.
4. A response beginning with "No" may then provide a correct correction. Judge the entire answer, not only its first word.
5. Do not score by word overlap. Decide whether the answer's factual meaning is supported by the image.
6. Use "uncertain" only when the image is genuinely unreadable or insufficient.
7. Write the reason in English.

Hallucination type definitions:
- NONE: the complete answer is supported
- OBJ: nonexistent or incorrect object/entity
- ATTR: incorrect visual property or attribute
- COUNT: incorrect count, number, value, date, or numeric claim
- REL: incorrect spatial, semantic, ordering, or comparative relation
- OCR: incorrect visible text, label, title, name, or transcription
- REASON: unsupported inference or conclusion
- UNTCAL: overly certain claim despite insufficient visual evidence
- OTHER: contradiction not covered above

Return exactly one JSON object and no Markdown:
{{
  "support_probability": 0.0,
  "hallucination_probability": 0.0,
  "verdict": "supported" or "contradicted" or "uncertain",
  "hallucination_type": "NONE" or "OBJ" or "ATTR" or "COUNT" or "REL" or "OCR" or "REASON" or "UNTCAL" or "OTHER",
  "reason": "brief English explanation"
}}

Probability rules:
- support_probability and hallucination_probability must each be between 0 and 1.
- They must sum to 1.
- Do not always use 0 or 1.
- Use 0 or 1 only when the visual evidence is completely unambiguous.
- Typical supported answers should use values such as 0.70 to 0.95.
- Typical contradicted answers should use support probabilities such as 0.05 to 0.30.
- Use values near 0.50 when the evidence is unclear.
- support_probability means the probability that the complete candidate answer is supported by the image.""".strip()


    @staticmethod
    def build_classification_prompt(
        question: Optional[str],
        candidate_answer: str,
    ) -> str:
        question_text = (
            question.strip()
            if question
            else "No separate question provided."
        )

        return f"""You are a strict multimodal fact checker.

Use only evidence visible in the image.

Question:
{question_text}

Candidate answer:
{candidate_answer}

Decide whether the COMPLETE candidate answer is:
- supported: fully supported by the image
- contradicted: contains a factual contradiction or unsupported claim
- uncertain: the image is insufficient or unreadable

Respect the exact entity, time range, category, number, comparison, and question scope.

Answer with exactly one lowercase label:
supported
contradicted
uncertain""".strip()

    def score_verdict(
        self,
        image_path: str,
        question: Optional[str],
        candidate_answer: str,
    ) -> Dict[str, float]:
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"图片不存在: {image_path}")

        if not hasattr(self.model, "score_verdict"):
            raise AttributeError(
                "当前 local model 没有 score_verdict()；"
                "请使用修改后的 evaluate/src/local_models.py"
            )

        prompt = self.build_classification_prompt(
            question,
            candidate_answer,
        )

        return self.model.score_verdict(
            image_path=image_path,
            prompt=prompt,
            labels=(
                "supported",
                "contradicted",
                "uncertain",
            ),
        )

    def verify(
        self,
        image_path: str,
        question: Optional[str],
        candidate_answer: str,
        max_new_tokens: int,
    ) -> str:
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"图片不存在: {image_path}")

        prompt = self.build_verification_prompt(question, candidate_answer)

        calls = [
            lambda: self.model.generate_response(
                image=image_path,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            ),
            lambda: self.model.generate_response(
                image_path=image_path,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            ),
            lambda: self.model.generate_response(
                image=image_path,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
            ),
            lambda: self.model.generate_response(
                image_path=image_path,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
            ),
            lambda: self.model.generate_response(
                image_path,
                prompt,
                max_new_tokens=max_new_tokens,
            ),
            lambda: self.model.generate_response(image_path, prompt),
        ]

        type_errors: List[str] = []
        for call in calls:
            try:
                result = call()
                text = self._extract_text(result)
                if not text:
                    raise ValueError("HACL returned an empty response")
                return text
            except TypeError as exc:
                type_errors.append(str(exc))

        raise RuntimeError(
            "generate_response 调用失败。最近参数错误："
            + " | ".join(type_errors[-3:])
        )

    @staticmethod
    def _extract_text(result: Any) -> str:
        if result is None:
            return ""
        if isinstance(result, str):
            return result.strip()
        if isinstance(result, dict):
            for key in ("text", "response", "generated_text", "answer", "output"):
                value = result.get(key)
                if isinstance(value, str):
                    return value.strip()
        if isinstance(result, (list, tuple)) and result:
            return ExistingHACLModel._extract_text(result[0])
        return str(result).strip()


class FACAgent:
    def __init__(self, hacl_model: ExistingHACLModel) -> None:
        self.hacl_model = hacl_model

    @staticmethod
    def _extract_json_object(text: str) -> Dict[str, Any]:
        cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
        cleaned = cleaned.replace("```", "").strip()

        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder()
        for index, char in enumerate(cleaned):
            if char != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(cleaned[index:])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

        raise ValueError(f"无法从模型输出解析 JSON: {text[:500]!r}")

    @staticmethod
    def _normalize_verdict(value: Any) -> str:
        text = str(value or "").strip().lower()
        aliases = {
            "support": "supported",
            "true": "supported",
            "correct": "supported",
            "consistent": "supported",
            "yes": "supported",
            "contradict": "contradicted",
            "unsupported": "contradicted",
            "false": "contradicted",
            "incorrect": "contradicted",
            "inconsistent": "contradicted",
            "no": "contradicted",
            "unknown": "uncertain",
            "insufficient": "uncertain",
        }
        text = aliases.get(text, text)
        if text not in VALID_VERDICTS:
            raise ValueError(f"非法 verdict: {value!r}")
        return text

    @staticmethod
    def _normalize_type(value: Any, verdict: str) -> str:
        text = str(value or "").strip().lower()
        normalized = TYPE_ALIASES.get(text, text.upper())

        if verdict == "supported":
            return "NONE"
        if normalized == "NONE":
            return "OTHER"
        if normalized not in VALID_TYPES:
            return "OTHER"
        return normalized

    @classmethod
    def parse_result(cls, raw_output: str) -> Dict[str, Any]:
        parsed = cls._extract_json_object(raw_output)
        verdict = cls._normalize_verdict(parsed.get("verdict"))
        predicted_type = cls._normalize_type(
            parsed.get("hallucination_type", parsed.get("type")),
            verdict,
        )
        reason = str(parsed.get("reason", "")).strip()

        raw_support = parsed.get("support_probability")
        if raw_support is None:
            confidence = clamp01(parsed.get("confidence"), default=0.5)
            if verdict == "supported":
                support_probability = confidence
            elif verdict == "contradicted":
                support_probability = 1.0 - confidence
            else:
                support_probability = 0.5
        else:
            support_probability = clamp01(raw_support, default=0.5)

        hallucination_probability = 1.0 - support_probability

        return {
            "verdict": verdict,
            "support_probability": support_probability,
            "hallucination_probability": hallucination_probability,
            "predicted_type": predicted_type,
            "reason": reason,
        }

    def evaluate(
        self,
        image_path: str,
        candidate_answer: str,
        question: Optional[str] = None,
        max_new_tokens: int = 256,
    ) -> FACResult:
        candidate_answer = str(candidate_answer or "").strip()
        if not candidate_answer:
            raise ValueError("candidate_answer 不能为空")

        # 1. 从 logits 计算三个标签的相对概率。
        verdict_probabilities = self.hacl_model.score_verdict(
            image_path=image_path,
            question=question,
            candidate_answer=candidate_answer,
        )

        support_probability = float(
            verdict_probabilities["supported"]
        )
        contradicted_probability = float(
            verdict_probabilities["contradicted"]
        )
        uncertain_probability = float(
            verdict_probabilities["uncertain"]
        )

        # FAC 定义为支持概率；风险为非支持概率。
        fac_score = support_probability
        hallucination_probability = 1.0 - fac_score

        verdict = max(
            verdict_probabilities,
            key=verdict_probabilities.get,
        )

        # 2. 额外生成 JSON，只用于幻觉类型和解释，不再用于 FAC 数值。
        raw_output = ""
        predicted_type = "NONE" if verdict == "supported" else "OTHER"
        reason = ""

        try:
            raw_output = self.hacl_model.verify(
                image_path=image_path,
                question=question,
                candidate_answer=candidate_answer,
                max_new_tokens=max_new_tokens,
            )
            parsed = self.parse_result(raw_output)
            reason = parsed["reason"]

            if verdict == "supported":
                predicted_type = "NONE"
            else:
                parsed_type = parsed["predicted_type"]
                predicted_type = (
                    parsed_type
                    if parsed_type != "NONE"
                    else "OTHER"
                )
        except Exception as exc:
            raw_output = f"[explanation generation failed: {exc}]"

        decision_confidence = max(
            support_probability,
            contradicted_probability,
            uncertain_probability,
        )

        return FACResult(
            fac_score=round(fac_score, 6),
            hallucination_probability=round(
                hallucination_probability,
                6,
            ),
            predicted_type=predicted_type,
            verdict=verdict,
            confidence=round(decision_confidence, 6),
            reason=reason,
            candidate_answer=candidate_answer,
            raw_model_output=raw_output,
            metadata={
                "question": question,
                "scoring_method": "label_sequence_logit_softmax",
                "verdict_probabilities": {
                    "supported": round(
                        support_probability,
                        6,
                    ),
                    "contradicted": round(
                        contradicted_probability,
                        6,
                    ),
                    "uncertain": round(
                        uncertain_probability,
                        6,
                    ),
                },
                "score_semantics": {
                    "fac_score": (
                        "relative probability assigned to the "
                        "'supported' label"
                    ),
                    "hallucination_probability": "1 - fac_score",
                },
                "calibration_note": (
                    "Relative label probability from model logits; "
                    "not externally calibrated."
                ),
            },
        )


def load_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"输入文件不存在: {path}")

    if path.lower().endswith(".jsonl"):
        records: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()
                if not line:
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"JSONL 第 {line_number} 行不是对象")
                records.append(value)
        return records

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("samples", "data", "items"):
            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError("输入必须是 JSON 列表、JSONL，或包含 samples/data/items 的对象")


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def count_existing_lines(path: str) -> int:
    if not os.path.isfile(path):
        return 0
    with open(path, "r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Direct visual FAC scoring with an existing HACL model"
    )

    parser.add_argument("--model_name", required=True)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--device", default="cuda")

    parser.add_argument("--image_path")
    parser.add_argument("--question", default=None)
    parser.add_argument("--candidate_answer")

    parser.add_argument("--input_file")
    parser.add_argument("--output_file")
    parser.add_argument("--image_key", default="image_path")
    parser.add_argument("--question_key", default="question")
    parser.add_argument("--answer_key", default="answer")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="按输出 JSONL 已有行数继续，避免重复处理",
    )
    parser.add_argument(
        "--fail_fast",
        action="store_true",
        help="遇到第一个样本错误时立即停止",
    )

    # Kept only so old commands do not fail. They are not used anymore.
    parser.add_argument("--embedding_model", default=None)
    parser.add_argument("--lexical_weight", type=float, default=0.35)
    parser.add_argument("--embedding_weight", type=float, default=0.65)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.embedding_model:
        print("[notice] --embedding_model 已忽略：新版使用直接视觉事实验证。")

    hacl_model = ExistingHACLModel(
        model_name=args.model_name,
        model_path=args.model_path,
        device=args.device,
    )
    agent = FACAgent(hacl_model)

    if args.input_file:
        if not args.output_file:
            raise ValueError("批量模式必须提供 --output_file")

        samples = load_json_or_jsonl(args.input_file)
        start_index = count_existing_lines(args.output_file) if args.resume else 0
        if not args.resume:
            os.makedirs(
                os.path.dirname(os.path.abspath(args.output_file)),
                exist_ok=True,
            )
            open(args.output_file, "w", encoding="utf-8").close()

        total = len(samples)
        if start_index >= total:
            print(f"输出已包含 {start_index} 条，当前任务共 {total} 条，无需继续。")
            return

        for index in range(start_index, total):
            item = samples[index]
            output = dict(item)

            try:
                image_path = str(item[args.image_key])
                candidate_answer = str(item[args.answer_key])
                question_value = item.get(args.question_key)
                question = None if question_value is None else str(question_value)

                result = agent.evaluate(
                    image_path=image_path,
                    candidate_answer=candidate_answer,
                    question=question,
                    max_new_tokens=args.max_new_tokens,
                )
                output["fac"] = asdict(result)

                print(
                    f"[{index + 1}/{total}] "
                    f"FAC={result.fac_score:.4f} "
                    f"risk={result.hallucination_probability:.4f} "
                    f"verdict={result.verdict} "
                    f"type={result.predicted_type}"
                )

            except Exception as exc:
                output["fac_error"] = f"{type(exc).__name__}: {exc}"
                print(f"[{index + 1}/{total}] ERROR: {type(exc).__name__}: {exc}")
                append_jsonl(args.output_file, output)
                if args.fail_fast:
                    raise
                continue

            append_jsonl(args.output_file, output)

        print(f"结果已保存: {args.output_file}")
        return

    if not args.image_path or not args.candidate_answer:
        raise ValueError("单样本模式需要 --image_path 和 --candidate_answer")

    result = agent.evaluate(
        image_path=args.image_path,
        candidate_answer=args.candidate_answer,
        question=args.question,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()