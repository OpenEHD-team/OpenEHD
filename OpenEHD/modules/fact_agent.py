from dataclasses import asdict


class FactAgent:
    def __init__(self, backend):
        self.backend = backend

    def verify(self, case):
        result = asdict(self.backend.fac(case))
        warning = None
        predicted_types = [{'OTHER': 'UNDETERMINED', 'NONE': 'NONE'}.get(
            result['predicted_type'], result['predicted_type'])]
        if result['raw_model_output'].startswith('[explanation generation failed:'):
            warning = result['raw_model_output']
        else:
            # The legacy script generates explanation separately from label scoring.
            # Preserve it, but surface disagreement instead of silently trusting it.
            try:
                parsed = self.backend._fac.parse_result(result['raw_model_output'])
                if parsed['verdict'] != result['verdict']:
                    warning = 'Generated explanation disagrees with the scored verdict'
                else:
                    predicted_types = parsed.get('predicted_types', predicted_types)
                    predicted_types = ['NONE' if label == 'NONE' else label
                                       for label in predicted_types]
            except (ValueError, AttributeError, TypeError):
                warning = 'Explanation could not be independently validated'
        return {**result, 'predicted_types': predicted_types,
                'status': 'ok', 'method': 'whole_answer_fac',
                'fact_score': result['fac_score'], 'explanation_warning': warning,
                'claims': [], 'score_semantics': 'Relative supported-label score, not atomic FAITHSCORE; not calibrated'}
