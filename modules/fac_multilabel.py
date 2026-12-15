"""Demo-only three-category explanations; the numerical FAC score is unchanged."""
import re


def build_multilabel_prompt(base_prompt):
    base_prompt = re.sub(
        r'Hallucination type definitions:.*?Return exactly one JSON object and no Markdown:',
        '''Hallucination type definitions:
- FACTUAL: incorrect image-grounded facts, including objects, colors, labels,
  directly observed quantities, or which chart section is larger.
- MATH_REASONING: incorrect calculation or mathematical inference, including
  arithmetic, formulas, inequalities, geometry, and conclusions from numerical premises.
- COMPOSITE: both factual errors AND mathematical reasoning errors occur.
- NONE: the complete answer is supported.
Do not call an answer COMPOSITE merely because it contains several factual errors.
Do not infer a mathematical reasoning error solely from an incorrect visual premise.
Select COMPOSITE only when there is evidence for errors in both categories.

Return exactly one JSON object and no Markdown:''',
        base_prompt, flags=re.S)
    lines = base_prompt.splitlines()
    for index, line in enumerate(lines):
        if '"hallucination_type":' in line:
            lines[index] = '  "hallucination_types": ["FACTUAL"],'
    return '\n'.join(lines) + '''

For hallucination_types, return an array containing exactly one category:
FACTUAL, MATH_REASONING, COMPOSITE, or NONE.
The array above is only a format example, not a default classification.
Use NONE only for supported answers. Explain the evidence for the category in reason.
If evidence is insufficient to classify, use an empty array and explain the limitation.
'''


def make_multilabel_agent(base_agent):
    class MultiLabelFAC(base_agent):
        @staticmethod
        def _normalize_type(value, verdict):
            if verdict == 'supported':
                return 'NONE'
            return {
                'FACTUAL': 'FACTUAL',
                'MATH_REASONING': 'MATH_REASONING',
                'COMPOSITE': 'COMPOSITE',
            }.get(str(value or '').strip().upper(), 'UNDETERMINED')

        @classmethod
        def parse_result(cls, raw_output):
            result = super().parse_result(raw_output)
            raw = cls._extract_json_object(raw_output)
            values = raw.get('hallucination_types')
            if values is None:
                values = [raw.get('hallucination_type', raw.get('type'))]
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, list):
                raise ValueError('hallucination_types must be an array')
            labels = []
            for value in values:
                label = cls._normalize_type(value, result['verdict'])
                if label not in labels:
                    labels.append(label)
            if not labels:
                labels = ['NONE'] if result['verdict'] == 'supported' else ['UNDETERMINED']
            if 'MATH_REASONING' in labels and 'FACTUAL' in labels:
                labels = ['COMPOSITE']
            elif 'COMPOSITE' in labels:
                labels = ['COMPOSITE']
            result['predicted_types'] = labels
            # Preserve the legacy string field for FinalAgent and existing clients.
            result['predicted_type'] = labels[0]
            return result

    return MultiLabelFAC
