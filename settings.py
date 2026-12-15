import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_settings(path=None):
    target = Path(path or os.environ.get('DEMO_CONFIG', ROOT / 'demo_config.json'))
    config = json.loads(target.read_text(encoding='utf-8')) if target.is_file() else {}
    defaults = {
        'mhalo_root': str(ROOT.parent / 'MHALO'),
        'model_path': '', 'lra_model_path': '', 'device': 'cuda',
        'max_new_tokens': 512, 'annotation_attempts': 3,
        'prompt_method': 'vanilla', 'dataset': 'test', 'image_root': '',
        'path_mappings': [],
        'hra_model_path': '', 'hra_threshold': 0.5,
        'lra_consistency_samples': 5, 'lra_consistency_temperature': 0.7,
        'lra_consistency_top_p': 0.9,
    }
    defaults.update(config)
    for key, env in [('mhalo_root', 'MHALO_ROOT'), ('model_path', 'HACL_MODEL_PATH'),
                     ('lra_model_path', 'LRA_MODEL_PATH')]:
        if os.environ.get(env):
            defaults[key] = os.environ[env]
    for key in ('mhalo_root', 'model_path', 'lra_model_path', 'image_root', 'hra_model_path'):
        if defaults[key]:
            p = Path(defaults[key]).expanduser()
            defaults[key] = str((ROOT / p).resolve() if not p.is_absolute() else p)
    return defaults


def normalize_case(case, settings):
    if not isinstance(case, dict):
        raise ValueError('Each case must be a JSON object')
    answer = case.get('candidate_answer', case.get('answer'))
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError('answer / candidate_answer must be a non-empty string')
    raw_path = case.get('image_path')
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError('image_path is required')
    mapped = raw_path.replace('\\', '/')
    for mapping in settings.get('path_mappings', []):
        prefix = mapping['from'].replace('\\', '/').rstrip('/')
        if mapped == prefix or mapped.startswith(prefix + '/'):
            mapped = str(Path(mapping['to']) / mapped[len(prefix):].lstrip('/'))
            break
    path = Path(mapped).expanduser()
    if not path.is_absolute():
        path = Path(settings.get('image_root') or ROOT) / path
    if not path.is_file():
        raise FileNotFoundError(f'Image not found: {path}. Configure path_mappings or image_path.')
    question = case.get('question') or ''
    if not isinstance(question, str):
        raise ValueError('question must be a string')
    return {**case, 'image_path': str(path.resolve()), 'question': question,
            'answer': answer, 'candidate_answer': answer}
