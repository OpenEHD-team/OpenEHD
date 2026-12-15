"""Adapt saved model answers without using reference answers as candidates."""
import csv
import hashlib
import json
from pathlib import Path


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_dataset(path, image_root='', answer_field='model_answer',
                 image_field='image_path', question_field='question', id_field='sample_id'):
    """Image root explicitly replaces original directories using unique filenames.

    Without image_root, relative paths are relative to the input file directory.
    Every source row is retained, including invalid rows, in the preflight report.
    """
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == '.xlsx':
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise ImportError('Excel input requires openpyxl: python -m pip install openpyxl') from exc
        workbook = load_workbook(path, read_only=True, data_only=False)
        try:
            if len(workbook.worksheets) != 1:
                raise ValueError('Excel input must contain one worksheet; export the intended sheet to a separate file')
            iterator = workbook.worksheets[0].iter_rows()
            header_cells = next(iterator, ())
            headers = [str(c.value).strip() if c.value is not None else '' for c in header_cells]
            if not headers or any(not h for h in headers) or len(headers) != len(set(headers)):
                raise ValueError('Excel headers must be non-empty and unique')
            rows = []
            for cells in iterator:
                if all(c.value is None for c in cells):
                    continue
                if any(c.data_type == 'f' for c in cells):
                    raise ValueError('Excel contains formulas; provide plain values for reproducible detection')
                rows.append(dict(zip(headers, [c.value for c in cells])))
        finally:
            workbook.close()
    elif path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            headers = reader.fieldnames or []
            if len(headers) != len(set(headers)):
                raise ValueError('Duplicate CSV column names')
            rows = list(reader)
    elif path.suffix.lower() == '.jsonl':
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    elif path.suffix.lower() == '.json':
        rows = json.loads(path.read_text(encoding='utf-8-sig'))
        if isinstance(rows, dict):
            containers = [rows[k] for k in ('samples', 'data', 'items') if isinstance(rows.get(k), list)]
            if len(containers) != 1:
                raise ValueError('JSON must be a list or contain one samples/data/items list')
            rows = containers[0]
    else:
        raise ValueError('Supported input formats: XLSX, CSV, JSON, JSONL')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Dataset is empty or not a list')
    image_index = None
    if image_root:
        root = Path(image_root).expanduser().resolve()
        if not root.is_dir():
            raise ValueError('Image root directory does not exist')
        image_index = {}
        for image in root.rglob('*'):
            if image.is_file():
                image_index.setdefault(image.name, []).append(image)
    entries, seen = [], set()
    for row_number, row in enumerate(rows, 1):
        entry = {'row_number': row_number, 'source': row, 'case': None, 'error': None}
        try:
            if not isinstance(row, dict):
                raise ValueError('Record must be an object')
            sid = row.get(id_field)
            if sid is None or not str(sid).strip():
                raise ValueError(f'Missing sample ID field: {id_field}')
            sid = str(sid)
            if sid in seen:
                raise ValueError(f'Duplicate sample ID: {sid}')
            seen.add(sid)
            for key in (image_field, question_field, answer_field):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f'Missing/empty text field: {key}; reference answers are not substituted')
            if row.get('status') not in (None, '', 'completed', 'ok', 'success'):
                raise ValueError(f"Generation status is {row['status']!r}")
            raw = row[image_field].replace('\\', '/')
            if image_index is not None:
                matches = image_index.get(raw.rsplit('/', 1)[-1], [])
                if len(matches) != 1:
                    raise ValueError(f'Image filename has {len(matches)} matches: {raw}')
                image = matches[0]
            else:
                image = Path(raw).expanduser()
                if not image.is_absolute():
                    image = path.parent / image
            from PIL import Image
            with Image.open(image) as img:
                img.verify()
            with Image.open(image) as img:
                img.convert('RGB').load()
            entry['image_sha256'] = file_hash(image)
            entry['case'] = {'id': sid, 'image_path': str(image.resolve()),
                             'question': row[question_field], 'answer': row[answer_field]}
        except Exception as exc:
            entry['error'] = f'{type(exc).__name__}: {exc}'
        entries.append(entry)
    return entries
