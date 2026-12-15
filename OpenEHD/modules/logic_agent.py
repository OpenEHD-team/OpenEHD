import re


def parse_tagged(raw, original):
    blocks = re.findall(r'<Tagged_Text>((?:(?!</?Tagged_Text>).)*)</Tagged_Text>', raw, re.S)
    if len(blocks) != 1:
        raise ValueError('Expected exactly one Tagged_Text block')
    tagged = blocks[0].strip()
    parts = re.split(r'(</?hallucination>)', tagged)
    plain, spans, start = '', [], None
    for part in parts:
        if part == '<hallucination>':
            if start is not None:
                raise ValueError('Nested hallucination tags')
            start = len(plain)
        elif part == '</hallucination>':
            if start is None or start == len(plain):
                raise ValueError('Unmatched or empty hallucination tag')
            spans.append({'text': plain[start:], 'start': start, 'end': len(plain)})
            start = None
        else:
            plain += part
    if start is not None:
        raise ValueError('Unclosed hallucination tag')
    if plain != original.strip():
        raise ValueError('LRA changed the answer; highlighting would be unreliable')
    shift = len(original) - len(original.lstrip())
    for span in spans:
        span['start'] += shift
        span['end'] += shift
    # Existing LRA includes an initial classification. Detect contradictions
    # between that decision and the final tags rather than calling it success.
    decision = re.search(r'majority_prediction=([01])', raw)
    inconsistent = decision is not None and bool(int(decision.group(1))) != bool(spans)
    return tagged, spans, inconsistent


def parse_consistency(raw):
    match = re.search(r'\[Consistency Info:\s*(.*?)\]', raw, re.S)
    if not match:
        return {'status': 'unavailable', 'reason': 'No repeated-sampling metadata was returned'}
    text = match.group(1)
    def integer(key):
        found = re.search(r'(?:^|,\s*)' + key + r'=(\d+)(?=,|\s*$)', text)
        if not found:
            raise ValueError('Missing LRA sampling count: ' + key)
        return int(found.group(1))
    n = integer('samples')
    if n < 2:
        return {'status': 'unavailable', 'samples': n,
                'reason': 'At least two LRA samples are required for HRA demo features'}
    h, normal = integer('hallucination_count'), integer('no_hallucination_count')
    if h + normal != n:
        raise ValueError('LRA sampling counts do not match sample count')
    prediction_match = re.search(r'(?:^|,\s*)predictions=([01](?:,[01])*)(?=\s*$)', text)
    predictions = [int(v) for v in prediction_match.group(1).split(',')] if prediction_match else None
    if predictions is not None and (len(predictions) != n or sum(predictions) != h):
        raise ValueError('LRA sample predictions disagree with counts')
    majority = int(h >= normal)  # Same conservative tie handling as local_models.py.
    if integer('majority_prediction') != majority:
        raise ValueError('LRA majority decision disagrees with counts')
    return {'status': 'ok', 'samples': n, 'hallucination_count': h,
            'no_hallucination_count': normal, 'predictions': predictions,
            'hallucination_rate': h / n, 'consistency_score': max(h, normal) / n}


class LogicAgent:
    def __init__(self, backend, attempts=3):
        self.backend, self.attempts = backend, attempts

    def analyze(self, case):
        raw, error = '', None
        for _ in range(max(1, self.attempts)):
            raw = self.backend.lra(case)
            if isinstance(raw, dict):
                from modules.lra_v2 import validate_structured_result
                return validate_structured_result(raw, case)
            try:
                tagged, spans, conflict = parse_tagged(raw, case['answer'])
            except ValueError as exc:
                error = str(exc)
                continue
            try:
                sampling = parse_consistency(raw)
            except ValueError as exc:
                sampling = {'status': 'error', 'reason': str(exc)}
            return {'status': 'uncertain' if conflict else 'ok', 'method': 'lra_annotation',
                    'verdict': 'uncertain' if conflict else ('contradicted' if spans else 'supported'),
                    'logic_score': None, 'tagged_answer': tagged, 'spans': spans,
                    'has_hallucination': bool(spans), 'raw_model_output': raw,
                    'sampling': sampling,
                    'lra_risk': sampling.get('hallucination_rate') if sampling['status'] == 'ok' else None,
                    'lra_consistency': sampling.get('consistency_score') if sampling['status'] == 'ok' else None,
                    'reason': 'Initial decision and final tags disagree' if conflict else
                    'LRA marked hallucinated spans' if spans else 'LRA did not mark hallucinated spans'}
        return {'status': 'error', 'method': 'lra_annotation', 'logic_score': None,
                'error': error, 'raw_model_output': raw, 'spans': []}
