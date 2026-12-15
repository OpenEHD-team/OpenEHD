"""Lossless record conversion. No model weights or GPU required.

Optional mapper callback: mapper({fields, aliases}) -> {target: source_path}.
Only field names are sent to it, never raw model answers or labels.
"""
import csv
import json
from collections import Counter
from pathlib import Path


ALIASES = {
    'id': ['id', 'sample_id', 'case_id', 'question_id', '编号', '样本编号'],
    'image_path': ['image_path', 'image', 'image_file', 'image_name', '图片路径', '图片'],
    'question': ['question', 'query', 'prompt', '问题'],
    'answer': ['model_answer', 'candidate_answer', 'generated_answer',
               'response', 'prediction', 'answer', '模型回答', '待检测回答'],
}
FORBIDDEN_ANSWERS = {'reference_answer', 'ground_truth', 'expected_answer',
                     'human_label', 'label', '标准答案', '参考答案'}


class ConversionError(ValueError):
    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report or {}


def get(row, key):
    value = row
    for part in key.split('.'):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def fields(row, prefix=''):
    result = []
    for key, value in row.items():
        path = prefix + str(key)
        if isinstance(value, dict):
            result.extend(fields(value, path + '.'))
        else:
            result.append(path)
    return result


def read_records(filename, records_key=None):
    path = Path(filename)
    suffix = path.suffix.lower()
    if suffix in ('.csv', '.tsv'):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, delimiter='\t' if suffix == '.tsv' else ',')
            headers = reader.fieldnames or []
            if len(set(headers)) != len(headers):
                raise ConversionError('Duplicate CSV column names')
            rows = list(reader)
            if any(None in row for row in rows):
                raise ConversionError('CSV contains rows wider than its header')
    elif suffix == '.jsonl':
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines()
                if line.strip()]
    elif suffix == '.json':
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        if records_key:
            data = get(data, records_key)
        elif isinstance(data, dict):
            candidates = [key for key, value in data.items() if isinstance(value, list)]
            if len(candidates) == 1:
                data = data[candidates[0]]
            elif candidates:
                raise ConversionError('Multiple record arrays; specify records_key')
            else:
                data = [data]
        rows = data
    elif suffix == '.xlsx':
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise ConversionError('XLSX requires: pip install openpyxl') from exc
        book = load_workbook(path, read_only=True, data_only=False)
        try:
            sheet = book[records_key] if records_key else book.active
            values = iter(sheet.iter_rows())
            header_cells = next(values, ())
            header = tuple(c.value for c in header_cells)
            if any(c.data_type == 'f' for c in header_cells):
                raise ConversionError('XLSX formulas are not accepted; export plain values')
            if any(not isinstance(h, str) or not h for h in header):
                raise ConversionError('XLSX header must contain nonempty strings')
            if len(set(header)) != len(header):
                raise ConversionError('Duplicate XLSX column names')
            rows = []
            for cells in values:
                if any(c.data_type == 'f' for c in cells):
                    raise ConversionError('XLSX formulas are not accepted; export plain values')
                row = tuple(c.value for c in cells)
                if any(v is not None for v in row):
                    rows.append(dict(zip(header, row)))
        finally:
            book.close()
    else:
        raise ConversionError('Supported formats: JSON, JSONL, CSV, TSV, XLSX')
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ConversionError('Record container must be a list of objects')
    return rows


def resolve_mapping(rows, explicit=None, mapper=None):
    available = sorted({key for row in rows for key in fields(row)})
    explicit = explicit or {}
    if set(explicit) - set(ALIASES):
        raise ConversionError('Unknown target fields in mapping')
    mapping, ambiguous = {}, {}
    for target, aliases in ALIASES.items():
        if target in explicit:
            key = explicit[target]
            if key not in available:
                raise ConversionError(f'Mapped field does not exist: {key}')
            mapping[target] = key
            continue
        matches = [key for key in available if key.lower() in aliases]
        if len(matches) == 1:
            mapping[target] = matches[0]
        elif len(matches) > 1:
            ambiguous[target] = matches
    if mapper and (ambiguous or len(mapping) < len(ALIASES)):
        proposal = mapper({'fields': available, 'aliases': ALIASES})
        if not isinstance(proposal, dict):
            raise ConversionError('Mapper must return an object')
        for target, key in proposal.items():
            if target not in explicit and target in ALIASES and key in available:
                mapping[target] = key
                ambiguous.pop(target, None)
    if ambiguous:
        raise ConversionError(f'Ambiguous fields; specify mapping: {ambiguous}')
    if mapping.get('answer', '').split('.')[-1].lower() in FORBIDDEN_ANSWERS:
        raise ConversionError('Reference answers and labels cannot be candidate answers')
    return mapping


class DataAdapterAgent:
    def __init__(self, settings=None, mapper=None):
        self.settings = settings or {}
        self.mapper = mapper

    def convert(self, inputs, *, allow_partial=False, validate_image=True):
        """inputs: [{path, mapping?, records_key?}]. Multiple files join by id.

        Atomic policy: any invalid row blocks output unless allow_partial=True.
        Returns (cases, report); never writes or modifies source files.
        """
        report = {'sources': [], 'errors': [], 'warnings': [], 'rejected': [],
                  'input_records': 0, 'merged_records': 0, 'valid_records': 0}
        merged = {}
        blocked = set()
        for source in inputs:
            rows = read_records(source['path'], source.get('records_key'))
            mapping = resolve_mapping(rows, source.get('mapping'), self.mapper) if rows else {}
            if rows and 'id' not in mapping:
                raise ConversionError('A unique id field is required; specify mapping', report)
            report['sources'].append({'path': str(source['path']), 'records': len(rows), 'mapping': mapping})
            report['input_records'] += len(rows)
            seen = set()
            for index, row in enumerate(rows):
                raw_id = get(row, mapping['id'])
                if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)) or not str(raw_id).strip():
                    report['errors'].append(f"{source['path']} row {index}: invalid id")
                    continue
                sid = str(raw_id)
                if sid in seen:
                    blocked.add(sid)
                    report['errors'].append(f'{sid}: duplicate id within a source')
                seen.add(sid)
                target = merged.setdefault(sid, {'id': sid})
                for key, field in mapping.items():
                    value = get(row, field)
                    if key == 'id' or value is None or value == '':
                        continue
                    if key in target and target[key] != value:
                        blocked.add(sid)
                        report['errors'].append(f'{sid}: conflicting {key} across files')
                    else:
                        target[key] = value
        report['merged_records'] = len(merged)
        cases = []
        for sid, case in merged.items():
            reasons = []
            if sid in blocked:
                reasons.append('duplicate id or conflicting fields')
            for key in ('image_path', 'question', 'answer'):
                value = case.get(key)
                if not isinstance(value, str) or not value.strip():
                    reasons.append(f'{key}: missing or not a nonempty string')
            if not reasons:
                raw = case['image_path']
                if raw.startswith(('http://', 'https://', 'data:')):
                    reasons.append('image must be a local file; download explicitly first')
                else:
                    mapped = raw.replace('\\', '/')
                    for item in self.settings.get('path_mappings', []):
                        prefix = item['from'].replace('\\', '/').rstrip('/')
                        if mapped == prefix or mapped.startswith(prefix + '/'):
                            mapped = str(Path(item['to']) / mapped[len(prefix):].lstrip('/'))
                            break
                    path = Path(mapped).expanduser()
                    if not path.is_absolute():
                        path = Path(self.settings.get('image_root') or self.settings.get('demo_root') or Path.cwd()) / path
                    if validate_image and not path.is_file():
                        reasons.append(f'Image not found: {path}')
                    elif validate_image:
                        try:
                            from PIL import Image
                            with Image.open(path) as image:
                                image.verify()
                        except Exception as exc:
                            reasons.append(f'Image unreadable: {exc}')
                    case['image_path'] = str(path.resolve())
            if reasons:
                report['rejected'].append({'id': sid, 'reasons': reasons})
            else:
                cases.append(case)
        report['valid_records'] = len(cases)
        report['status'] = 'error' if report['errors'] or report['rejected'] else 'ok'
        if report['status'] == 'error' and not allow_partial:
            raise ConversionError('Conversion rejected records; inspect report', report)
        if report['status'] == 'error':
            report['status'] = 'partial'
        return cases, report
