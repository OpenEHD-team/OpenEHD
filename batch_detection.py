"""Sequential detection with atomic checkpoints and explicit source preservation."""
import csv
import hashlib
import json
import os
from pathlib import Path
import time
from dataset_adapter import file_hash


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def result_row(record):
    source = record['source'] if isinstance(record['source'], dict) else {}
    result = record.get('result') or {}
    fact, logic, hra = (result.get(k, {}) for k in ('fact', 'logic', 'hra'))
    return {
        'sample_id': record['sample_id'], 'image_path': record.get('image_path', ''),
        'question': record.get('question', ''), 'model_name': source.get('model_name', ''),
        'model_answer': record.get('model_answer', ''),
        'human_hallucination_label': source.get('human_hallucination_label', source.get('human_label', '')),
        'system_prediction_label': hra.get('prediction') if hra.get('status') == 'ok' else None,
        'status': record['status'], 'fac_score': fact.get('fact_score'),
        'fac_verdict': fact.get('verdict'),
        'fac_types': ', '.join(fact.get('predicted_types', [fact.get('predicted_type', '')])),
        'lra_status': logic.get('status'), 'lra_tagged_answer': logic.get('tagged_answer'),
        'risk_score': hra.get('risk_score'), 'hra_result': hra.get('result'),
        'rule_result': result.get('final', {}).get('result'),
        'error': record.get('error', ''), 'elapsed_seconds': record.get('elapsed_seconds'),
    }


def export_csv(output, records):
    if not records:
        return
    rows = [result_row(record) for record in records]
    temp = output / 'predictions.csv.tmp'
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(output / 'predictions.csv')


def run_batch(entries, settings, output_dir, pipeline_factory, resume=False,
              retry_failed=False, progress=None):
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Include Demo and imported MHALO source revisions in resume identity.
    root = Path(__file__).resolve().parent
    code = {str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob('*.py'))
            if 'outputs' not in p.relative_to(root).parts and 'tests' not in p.relative_to(root).parts}
    external = Path(settings.get('mhalo_root', root / 'MHALO'))
    for name in ('faithscore.py', 'evaluate/src/local_models.py',
                 'evaluate/src/local_models_fac1.py', 'evaluate/src/config.py'):
        p = external / name
        if p.is_file():
            code['external/' + name] = file_hash(p)
    protocol = {'settings': settings, 'entries': entries, 'code_sha256': code}
    identity = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    lock = output / '.batch.lock'
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('Output is locked. Stop the other batch; after a crash remove .batch.lock only after confirming no batch is running.')
    os.close(fd)
    try:
        manifest, checkpoint = output / 'manifest.json', output / 'results.json'
        if manifest.exists():
            if not resume:
                raise ValueError('Output already exists; use resume or a new output directory')
            if json.loads(manifest.read_text(encoding='utf-8'))['identity'] != identity:
                raise ValueError('Input, images, configuration or code changed; use a new output directory')
        else:
            if checkpoint.exists():
                raise ValueError('Checkpoint exists without manifest; use a new directory')
            atomic_json(manifest, {'identity': identity, 'settings': settings, 'code_sha256': code,
                                  'total': len(entries), 'created_at': time.time()})
        records = json.loads(checkpoint.read_text(encoding='utf-8')) if checkpoint.exists() else []
        done = {r['row_number']: r for r in records}
        if len(done) != len(records) or not set(done).issubset({e['row_number'] for e in entries}):
            raise ValueError('Checkpoint has duplicate or unknown rows')
        pipeline = None
        for index, entry in enumerate(entries, 1):
            old = done.get(entry['row_number'])
            if old and (old['status'] == 'ok' or not retry_failed):
                if progress:
                    progress(index, len(entries), old)
                continue
            case = entry['case']
            source_id = entry['source'].get('sample_id', entry['row_number']) if isinstance(entry['source'], dict) else entry['row_number']
            record = {'row_number': entry['row_number'], 'sample_id': case['id'] if case else str(source_id),
                      'source': entry['source'], 'status': 'error', 'result': None,
                      'image_path': case['image_path'] if case else '',
                      'question': case['question'] if case else '',
                      'model_answer': case['answer'] if case else ''}
            started = time.monotonic()
            try:
                if entry['error']:
                    raise ValueError(entry['error'])
                if file_hash(case['image_path']) != entry['image_sha256']:
                    raise ValueError('Image changed after preflight')
                if pipeline is None:
                    pipeline = pipeline_factory(settings)
                # Pass only image/question/candidate; human/reference labels remain in source.
                result = pipeline.run(dict(case))
                record['result'] = result
                failures = [k for k in ('fact', 'logic') if result.get(k, {}).get('status') != 'ok']
                if settings.get('hra_model_path') and result.get('hra', {}).get('status') != 'ok':
                    failures.append('hra')
                record['status'] = 'error' if failures else 'ok'
                record['error'] = 'Incomplete stages: ' + ', '.join(failures) if failures else ''
            except Exception as exc:
                record['error'] = f'{type(exc).__name__}: {exc}'
            record['elapsed_seconds'] = round(time.monotonic() - started, 3)
            if old:
                record['previous_attempts'] = old.get('previous_attempts', []) + [
                    {k: v for k, v in old.items() if k != 'previous_attempts'}]
            done[entry['row_number']] = record
            records = [done[k] for k in sorted(done)]
            atomic_json(checkpoint, records)
            export_csv(output, records)
            if progress:
                progress(index, len(entries), record)
        records = [done[k] for k in sorted(done)]
        export_csv(output, records)
        atomic_json(output / 'summary.json', {'total': len(entries), 'saved': len(records),
                    'ok': sum(r['status'] == 'ok' for r in records),
                    'error': sum(r['status'] != 'ok' for r in records),
                    'note': 'No AUROC/F1 computed. Empty/uncertain human labels are not negative labels.'})
        return records
    finally:
        lock.unlink(missing_ok=True)
