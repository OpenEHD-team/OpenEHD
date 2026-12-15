"""Existing HRA V4 weights with explicitly disclosed online demo features.

The trained lra_risk was 1-F1M. This demo substitutes repeated-sampling rate.
It is not an equivalent inference distribution, nor a calibrated probability.
"""
import json
import math
from pathlib import Path

FEATURES = ['lra_risk', 'lra_consistency', 'fac_risk', 'fac_score',
            'fac_confidence', 'joint_consistency']
NOTICE = ('Demo score using existing HRA V4 weights. lra_risk uses online '
          'hallucination vote rate instead of training-time 1-F1M; '
          'fac_confidence is fixed at the training value 0.5. '
          'This is not the original V4 evaluation or a calibrated error probability.')


def probability(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + ' must be a number')
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(name + ' must be finite and between 0 and 1')
    return value


def read_metadata(model_dir):
    folder = Path(model_dir)
    for name in ('hra_agent_v4.pth', 'config.json', 'scaler.json'):
        if not (folder / name).is_file():
            raise FileNotFoundError('Missing HRA model file: ' + str(folder / name))
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8-sig'))
    if config.get('input_dim') != 6 or config.get('features') != FEATURES:
        raise ValueError('Expected the exact six-feature HRA V4 configuration; V2 is incompatible')
    scaler = json.loads((folder / 'scaler.json').read_text(encoding='utf-8-sig'))
    mean, scale = scaler.get('mean'), scaler.get('scale')
    if not isinstance(mean, list) or not isinstance(scale, list) or len(mean) != 6 or len(scale) != 6:
        raise ValueError('HRA scaler must contain six means and scales')
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in mean + scale) or not all(v > 0 for v in scale):
        raise ValueError('HRA scaler contains invalid means/scales')
    return config, scaler


def build_demo_features(fact, logic):
    if fact.get('status') != 'ok' or logic.get('status') != 'ok':
        raise ValueError('Both FAC and LRA must complete without internal conflicts')
    sampling = logic.get('sampling', {})
    n = sampling.get('samples')
    if sampling.get('status') != 'ok' or not isinstance(n, int) or n < 2:
        raise ValueError('HRA requires repeated LRA sampling; enable lra_consistency_samples=5')
    h, normal = sampling.get('hallucination_count'), sampling.get('no_hallucination_count')
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (h, normal)) or h + normal != n:
        raise ValueError('Invalid LRA sampling counts')
    lra_risk, consistency = h / n, max(h, normal) / n
    if abs(probability(sampling.get('hallucination_rate'), 'LRA rate') - lra_risk) > 1e-6:
        raise ValueError('LRA rate disagrees with sampling counts')
    if abs(probability(sampling.get('consistency_score'), 'LRA consistency') - consistency) > 1e-6:
        raise ValueError('LRA consistency disagrees with sampling counts')
    support = probability(fact.get('fac_score'), 'FAC support')
    risk = probability(fact.get('hallucination_probability'), 'FAC risk')
    if abs(support + risk - 1) > 2e-6:
        raise ValueError('FAC support and risk must sum to 1')
    return dict(lra_risk=lra_risk, lra_consistency=consistency,
                fac_risk=risk, fac_score=support, fac_confidence=0.5,
                joint_consistency=consistency * 0.5)


class RiskAgent:
    def __init__(self, model_path='', threshold=0.5):
        self.model_path = model_path
        self.threshold = probability(threshold, 'HRA threshold')
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        import torch
        import torch.nn as nn
        _, scaler = read_metadata(self.model_path)

        class HRA(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Dropout(0.1),
                                         nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))

            def forward(self, x):
                return self.net(x).squeeze(1)

        model = HRA().cpu()
        state = torch.load(Path(self.model_path) / 'hra_agent_v4.pth',
                           map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
        if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
            raise ValueError('HRA weights contain non-finite values')
        model.eval()
        self.mean = torch.tensor(scaler['mean'], dtype=torch.float32)
        self.scale = torch.tensor(scaler['scale'], dtype=torch.float32)
        self.model = model

    def predict_features(self, features):
        """Explicit vector scoring; also used to verify original V4 inference."""
        import torch
        values = [probability(features.get(name), name) for name in FEATURES]
        self._load()
        with torch.inference_mode():
            x = (torch.tensor([values], dtype=torch.float32) - self.mean) / self.scale
            if not torch.isfinite(x).all():
                raise ValueError('HRA normalized features are not finite')
            score = torch.sigmoid(self.model(x)).item()
        if not math.isfinite(score):
            raise ValueError('HRA produced an invalid score')
        return score

    def evaluate(self, fact, logic):
        base = {'risk_score': None, 'prediction': None, 'method': 'hra_v4_online_demo',
                'threshold': self.threshold, 'device': 'cpu', 'notice': NOTICE,
                'feature_mode': 'online_proxy', 'features': None}
        if not self.model_path:
            return {**base, 'status': 'disabled', 'reason': 'hra_model_path is not configured'}
        try:
            features = build_demo_features(fact, logic)
        except ValueError as exc:
            return {**base, 'status': 'unavailable', 'reason': str(exc)}
        base['features'] = features
        try:
            score = self.predict_features(features)
        except Exception as exc:
            return {**base, 'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
        return {**base, 'status': 'ok', 'risk_score': score,
                'prediction': int(score >= self.threshold),
                'result': 'HALLUCINATION DETECTED' if score >= self.threshold else 'NO HALLUCINATION DETECTED',
                'feature_sources': {'lra_risk': 'online vote rate; replaces training-time 1-F1M',
                    'lra_consistency': 'majority vote fraction', 'fac_risk': '1 - FAC support',
                    'fac_score': 'FAC support', 'fac_confidence': 'training-compatible constant 0.5',
                    'joint_consistency': 'lra_consistency * 0.5'}}
