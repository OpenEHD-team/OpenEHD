import argparse
import json
from pathlib import Path
from pipeline import HallucinationPipeline
from settings import ROOT, load_settings


def main():
    parser = argparse.ArgumentParser(description='Real whole-answer FAC + LRA demo')
    parser.add_argument('--input', default=str(ROOT / 'demo_cases.json'))
    parser.add_argument('--output', default=str(ROOT / 'outputs/result.json'))
    parser.add_argument('--config')
    parser.add_argument('--check', action='store_true', help='Validate paths without loading weights')
    args = parser.parse_args()
    settings = load_settings(args.config)
    cases = json.loads(Path(args.input).read_text(encoding='utf-8'))
    if not isinstance(cases, list):
        raise ValueError('Input must be a JSON list')
    if args.check:
        from settings import normalize_case
        errors = []
        for name in ('faithscore.py', 'evaluate/src/local_models_fac1.py',
                     'evaluate/src/local_models.py', 'evaluate/src/config.py'):
            if not (Path(settings['mhalo_root']) / name).is_file():
                errors.append('Missing MHALO source: ' + name)
        if not settings['model_path'] or not Path(settings['model_path']).is_dir():
            errors.append('Set model_path / HACL_MODEL_PATH to an existing checkpoint directory')
        if settings['lra_model_path'] and not Path(settings['lra_model_path']).is_dir():
            errors.append('lra_model_path does not exist')
        if settings.get('hra_model_path'):
            from modules.risk_agent import read_metadata
            try:
                read_metadata(settings['hra_model_path'])
            except Exception as exc:
                errors.append('HRA model: ' + str(exc))
        for case in cases:
            try:
                normalize_case(case, settings)
            except Exception as exc:
                errors.append(f"{case.get('id', '?')}: {exc}")
        print(json.dumps({'status': 'error' if errors else 'ok', 'errors': errors,
                          'note': 'Path checks only; no GPU inference performed.'}, ensure_ascii=False, indent=2))
        return bool(errors)
    pipeline = HallucinationPipeline(settings)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results, failed = [], False
    for index, case in enumerate(cases, 1):
        result = pipeline.run(case)
        results.append(result)
        failed |= any(result[stage].get('status') == 'error' for stage in ('fact', 'logic'))
        failed |= result.get('hra', {}).get('status') in ('error', 'unavailable')
        print(f"[{index}/{len(cases)}] {case.get('id', index)}: {result['final']['result']}")
        hra = result.get('hra', {})
        if hra.get('status') == 'ok':
            print(f"  HRA demo risk={hra['risk_score']:.4f} decision={hra['result']}")
        elif hra.get('status') != 'disabled':
            print('  HRA unavailable:', hra.get('error', hra.get('reason')))
        # Atomic replacement keeps a valid result file if a later sample fails.
        temp = output.with_suffix(output.suffix + '.tmp')
        temp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(output)
    if not cases:
        output.write_text('[]\n', encoding='utf-8')
    print(f'Saved: {output}')
    return failed


if __name__ == '__main__':
    raise SystemExit(main())
