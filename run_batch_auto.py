"""Batch detector with optional local-model schema mapping and frozen imports."""
import argparse
import json
from pathlib import Path
from dataset_adapter import load_dataset
from batch_detection import run_batch
from settings import load_settings
from data_adapter.batch_import import freeze_import
from data_adapter.local_mapper import LocalSchemaMapper
from data_adapter.transformers_mapper import TransformersSchemaMapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', default='outputs/auto_detection')
    parser.add_argument('--import-dir', help='Default: OUTPUT_import, kept separate from batch checkpoints')
    parser.add_argument('--config')
    parser.add_argument('--images', default='')
    parser.add_argument('--mapping', help='JSON object with id/image_path/question/answer source field paths')
    parser.add_argument('--records-key', help='JSON record array path, or XLSX worksheet name')
    parser.add_argument('--local-base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--local-model', help='Served local model name. If omitted, use rules only')
    parser.add_argument('--local-key-env', default='', help='Environment variable containing API key, if needed')
    parser.add_argument('--adapter-backend', choices=['local-transformers', 'http', 'rules'], default='local-transformers')
    parser.add_argument('--adapter-model-path', default=None)
    parser.add_argument('--adapter-device', default='cuda:0')
    parser.add_argument('--force-model-mapping', action='store_true', help='Use model even for known field aliases, once per new import')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    if args.retry_failed and not args.resume:
        parser.error('--retry-failed requires --resume')
    settings = load_settings(args.config)
    explicit = json.loads(Path(args.mapping).read_text(encoding='utf-8-sig')) if args.mapping else {}
    if args.adapter_backend == 'local-transformers':
        mapper = TransformersSchemaMapper(args.adapter_model_path or settings['model_path'], args.adapter_device)
        mapper_identity = {'mode': 'local_transformers', **mapper.config, 'prompt_version': 1}
    elif args.adapter_backend == 'http':
        if not args.local_model:
            parser.error('--adapter-backend http requires --local-model')
        mapper = LocalSchemaMapper(args.local_base_url, args.local_model, args.local_key_env)
        mapper_identity = {'mode': 'local_http', 'base_url': args.local_base_url,
                           'model': args.local_model, 'prompt_version': 1}
    else:
        mapper, mapper_identity = None, None
        if args.force_model_mapping:
            parser.error('--force-model-mapping is incompatible with rules backend')
    images = str(Path(args.images).expanduser().resolve()) if args.images else ''
    source, meta = freeze_import(args.input, args.import_dir or (args.output + '_import'),
        explicit=explicit, mapper=mapper, mapper_identity=mapper_identity,
        records_key=args.records_key, path_mappings=settings.get('path_mappings', []),
        image_root=images, resume=args.resume, force_mapper=args.force_model_mapping)
    print('Frozen field mapping: ' + json.dumps(meta['mapping'], ensure_ascii=False), flush=True)
    entries = load_dataset(str(source), images, 'answer', 'image_path', 'question', 'id')
    if args.check:
        errors = [{'row': e['row_number'], 'error': e['error']} for e in entries if e['error']]
        print(json.dumps({'total': len(entries), 'valid': len(entries)-len(errors), 'errors': errors,
                          'note': 'Data/image checks only. Mapping model may be called; detector weights not loaded.'},
                         ensure_ascii=False, indent=2))
        return bool(errors)
    from pipeline import HallucinationPipeline
    def progress(index, total, row):
        hra = (row.get('result') or {}).get('hra', {})
        print(f"[{index}/{total}] ID={row['sample_id']} status={row['status']} risk={hra.get('risk_score')} {row.get('error', '')}", flush=True)
    records = run_batch(entries, settings, args.output, HallucinationPipeline,
                        args.resume, args.retry_failed, progress)
    print('Saved results.json, predictions.csv and summary.json in ' + args.output)
    return any(r['status'] != 'ok' for r in records)


if __name__ == '__main__':
    raise SystemExit(main())
