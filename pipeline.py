from threading import RLock
from modules.backend import Backend
from modules.fact_agent import FactAgent
from modules.logic_agent import LogicAgent
from modules.consistency_agent import ConsistencyAgent
from modules.final_agent import FinalAgent
from modules.risk_agent import RiskAgent
from settings import load_settings, normalize_case


class HallucinationPipeline:
    def __init__(self, settings=None, backend=None):
        self.settings = settings if settings is not None else load_settings()
        self.backend = backend if backend is not None else Backend(self.settings)
        self.fact = FactAgent(self.backend)
        self.logic = LogicAgent(self.backend, self.settings.get('annotation_attempts', 3))
        self.consistency, self.final = ConsistencyAgent(), FinalAgent()
        self.hra = RiskAgent(self.settings.get('hra_model_path', ''),
                             self.settings.get('hra_threshold', 0.5))
        self.lock = RLock()

    def run(self, case):
        with self.lock:
            contrastive = {'status': 'disabled', 'prediction': None, 'risk_score': None,
                           'reason': 'No real contrastive backend is configured; canned results are not used.'}
            try:
                normalized = normalize_case(case, self.settings)
            except Exception as exc:
                normalized = case
                fact = logic = {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
            else:
                try:
                    fact = self.fact.verify(normalized)
                except Exception as exc:
                    fact = {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
                try:
                    logic = self.logic.analyze(normalized)
                except Exception as exc:
                    logic = {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
            consistency = self.consistency.check(contrastive, fact, logic)
            hra = self.hra.evaluate(fact, logic)
            final = self.final.evaluate(contrastive, fact, logic, consistency, hra)
            from modules.sentence_localizer import run_pipeline_localization # SENTENCE_LOCALIZATION_V1
            _localization_result = {'input': normalized, 'contrastive': contrastive, 'fact': fact,
                    'logic': logic, 'consistency': consistency, 'hra': hra, 'final': final}
            _localization_result["localization"] = run_pipeline_localization(self, normalized)
            return _localization_result
