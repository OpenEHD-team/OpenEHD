"""Detect hallucinations in frozen HaloQuest/Qwen answers."""
import argparse
import json
from dataset_adapter import load_dataset
from batch_detection import run_batch
from settings import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Saved XLSX, CSV, JSON or complete JSONL records')
    parser.add_argument('--output', default='outputs/haloquest_detection')
    parser.add_argument('--config')
    parser.add_argument('--images', default='', help='Optional replacement image root; filenames must be unique')
    parser.add_argument('--answer-field', default='model_answer')
    parser.add_argument('--image-field', default='image_path')
    parser.add_argument('--question-field', default='question')
    parser.add_argument('--id-field', default='sample_id')
    parser.add_argument('--check', action='store_true', help='Validate all records/images without GPU inference')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    if args.retry_failed and not args.resume:
        parser.error('--retry-failed requires --resume')
    entries = load_dataset(args.input, args.images, args.answer_field, args.image_field,
                           args.question_field, args.id_field)
    if args.check:
        errors = [{'row': e['row_number'], 'error': e['error']} for e in entries if e['error']]
        print(json.dumps({'total': len(entries), 'valid': len(entries)-len(errors),
              'errors': errors, 'note': 'Data and image checks only; model inference not tested.'}, ensure_ascii=False, indent=2))
        return bool(errors)
    from pipeline import HallucinationPipeline
    def progress(index, total, row):
        hra = (row.get('result') or {}).get('hra', {})
        print(f"[{index}/{total}] ID={row['sample_id']} status={row['status']} risk={hra.get('risk_score')} {row.get('error', '')}", flush=True)
    records = run_batch(entries, load_settings(args.config), args.output, HallucinationPipeline,
                        args.resume, args.retry_failed, progress)
    print('Saved results.json, predictions.csv and summary.json in ' + args.output)
    return any(r['status'] != 'ok' for r in records)


if __name__ == '__main__':
    raise SystemExit(main())
