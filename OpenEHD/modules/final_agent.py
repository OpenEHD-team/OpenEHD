class FinalAgent:
    def evaluate(self, contrastive, fact, logic, consistency, hra=None):
        result = {'result': 'UNABLE TO DETERMINE', 'type': 'Undetermined',
                  'risk': 'Unknown', 'confidence': None,
                  'evidence': {'fac_verdict': fact.get('verdict'),
                               'lra_verdict': logic.get('verdict'), 'spans': logic.get('spans', [])}}
        if fact.get('status') == 'error' or logic.get('status') == 'error':
            result['reason'] = 'At least one model stage failed; partial evidence is retained.'
        elif consistency['status'] in ('unavailable', 'uncertain'):
            result['reason'] = 'Evidence is uncertain or an internal LRA decision conflicts with its tags.'
        elif consistency['status'] == 'disagreement':
            result.update(result='NEEDS REVIEW', reason='FAC and LRA disagree. Inspect both outputs.')
        elif fact.get('verdict') == 'contradicted':
            kind = fact.get('predicted_type', 'OTHER')
            if fact.get('explanation_warning'):
                kind = 'Undetermined'
            result.update(result='HALLUCINATION DETECTED', type=kind, risk='Detected',
                          reason='FAC rejects the answer and LRA marks hallucinated content.')
        elif fact.get('verdict') == 'supported':
            result.update(result='NO HALLUCINATION DETECTED', type='None detected', risk='Not detected',
                          reason='Both checks support the answer; this is not a guarantee of correctness.')
        else:
            result['reason'] = 'Unknown verdict; no decision was fabricated.'
        # Preserve the existing evidence-based summary. HRA is an additional
        # learned decision, not a replacement for either agent's conclusion.
        result['risk_score'] = hra.get('risk_score') if hra else None
        result['hra_status'] = hra.get('status') if hra else 'disabled'
        result['hra_result'] = hra.get('result') if hra else None
        result['hra_threshold'] = hra.get('threshold') if hra else None
        result['risk_score_semantics'] = hra.get('notice') if hra else None
        return result
