"""Read-only imports and dependency injection for the existing MHALO code.

No import-path monkey patching and no __pycache__ writes into MHALO.
FAC retains faithscore.py's whole-answer scoring, using fac1's compatible API.
"""
import base64
import hashlib
import math
import sys
import types
from pathlib import Path
from threading import RLock
from modules.efficient_fac import score_verdict as efficient_score_verdict
from modules.fac_multilabel import build_multilabel_prompt, make_multilabel_agent


def load_source(path):
    path = Path(path).resolve()
    name = '_demo_external_' + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    if name in sys.modules:
        return sys.modules[name]
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module  # dataclasses needs registration during execution
    try:
        exec(compile(path.read_text(encoding='utf-8-sig'), str(path), 'exec'), module.__dict__)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


class Backend:
    def __init__(self, settings):
        self.settings = settings
        self.lock = RLock()
        self._fac = None
        self._raw = None
        self._lra_source = None

    def _load(self):
        if self._fac is not None:
            return
        path = self.settings.get('model_path')
        if not path or not Path(path).is_dir():
            raise FileNotFoundError('Set HACL_MODEL_PATH or demo_config.json model_path to the actual checkpoint directory')
        if self.settings.get('device', 'cuda') != 'cuda':
            raise ValueError('The supplied MHALO wrapper requires CUDA. Use CUDA_VISIBLE_DEVICES to select GPU.')
        root = Path(self.settings['mhalo_root'])
        fac_module = load_source(root / 'faithscore.py')
        model_module = load_source(root / 'evaluate/src/local_models_fac1.py')
        raw = model_module.get_local_model('local/HACL-InternVL', model_path=path,
                                           device='cuda', bf16=True)

        class InjectedFAC(fac_module.ExistingHACLModel):
            @staticmethod
            def build_verification_prompt(question, candidate_answer):
                return build_multilabel_prompt(
                    fac_module.ExistingHACLModel.build_verification_prompt(question, candidate_answer))

            def _build_model(self):
                return raw

            def score_verdict(self, image_path, question, candidate_answer):
                probabilities = efficient_score_verdict(
                    self.model, image_path,
                    self.build_classification_prompt(question, candidate_answer))
                labels = {'supported', 'contradicted', 'uncertain'}
                if set(probabilities) != labels:
                    raise ValueError('FAC backend must return exactly three verdict probabilities')
                values = [float(probabilities[k]) for k in labels]
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                    raise ValueError('Invalid FAC probabilities')
                if not math.isclose(sum(values), 1, abs_tol=1e-4):
                    raise ValueError('FAC probabilities do not sum to 1')
                return probabilities

        self._raw = raw
        agent_class = make_multilabel_agent(fac_module.FACAgent)
        self._fac = agent_class(InjectedFAC('local/HACL-InternVL', model_path=path))

    def fac(self, case):
        with self.lock:
            self._load()
            return self._fac.evaluate(image_path=case['image_path'], question=case['question'],
                                      candidate_answer=case['answer'],
                                      max_new_tokens=self.settings['max_new_tokens'])

    def lra(self, case):
        from modules.lra_v2 import run_backend_lra
        return run_backend_lra(self, case)
