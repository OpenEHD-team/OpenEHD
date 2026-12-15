"""Frozen import layer for the existing load_dataset/run_batch interfaces."""
import hashlib
import json
from pathlib import Path
from .agent import ALIASES, FORBIDDEN_ANSWERS, fields, get, read_records


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def choose_mapping(rows, explicit=None, mapper=None, force_mapper=False):
    explicit = explicit or {}
    available = sorted({key for row in rows for key in fields(row)})
    mapping = {}
    if set(explicit) - set(ALIASES):
        raise ValueError('Unknown mapping targets')
    unresolved = []
    for target, aliases in ALIASES.items():
        if target in explicit:
            mapping[target] = explicit[target]
        else:
            matches = [key for key in available if key.lower() in aliases]
            if len(matches) == 1:
                mapping[target] = matches[0]
            else:
                unresolved.append(target)
    requested = [key for key in ALIASES if key not in explicit] if force_mapper else unresolved
    if requested and mapper:
        proposal = mapper({'fields': available, 'targets': requested,
                           'meaning': {'answer': 'candidate model response, not reference answer'}})
        if not isinstance(proposal, dict) or any(k not in ALIASES for k in proposal):
            raise ValueError('Invalid local model mapping targets')
        for target in requested:
            if target in proposal:
                mapping[target] = proposal[target]
    for target in ALIASES:
        key = mapping.get(target)
        if not isinstance(key, str) or key not in available:
            raise ValueError(f'Cannot resolve {target}; provide explicit mapping JSON')
    if len(set(mapping.values())) != len(mapping):
        raise ValueError('One source field cannot serve multiple target fields')
    tokens = mapping['answer'].lower().split('.')
    if any(token in FORBIDDEN_ANSWERS for token in tokens) or any(
        term in mapping['answer'].lower() for term in ('reference', 'ground_truth', 'human_label', '参考答案', '标准答案')
    ):
        raise ValueError('Candidate answer mapping points to a reference/label field')
    return mapping


def freeze_import(input_path, import_dir, *, explicit=None, mapper=None,
                  mapper_identity=None, records_key=None, path_mappings=None,
                  image_root='', resume=False, force_mapper=False):
    """Read one batch file. Keep EVERY row and full source; freeze mapping once.

    image_root retains existing loader's filename replacement semantics.
    Returns (normalized JSON file, frozen metadata).
    """
    input_path = Path(input_path).expanduser().resolve()
    folder = Path(import_dir).expanduser().resolve()
    normalized = folder / 'normalized_records.json'
    manifest = folder / 'import_manifest.json'
    identity = {'input_path': str(input_path), 'input_sha256': digest(input_path),
                'explicit_mapping': explicit or {}, 'records_key': records_key,
                'path_mappings': path_mappings or [], 'images': image_root,
                'mapper': mapper_identity or {'mode': 'rules'}, 'force_mapper': force_mapper,
                'adapter_version': 3}
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding='utf-8'))
        if meta['source_identity'] != identity:
            raise ValueError('Import source/options changed; choose a new import/output directory')
        if not normalized.is_file() or digest(normalized) != meta['normalized_sha256']:
            raise ValueError('Frozen import missing or modified; choose a new import/output directory')
        return normalized, meta
    if resume:
        raise ValueError('Resume requires an existing frozen import manifest')
    # Read before creating cache; malformed input is never replaced by an empty batch.
    rows = read_records(input_path, records_key)
    if not rows:
        raise ValueError('Dataset is empty')
    mapping = choose_mapping(rows, explicit, mapper, force_mapper)
    converted = []
    for row in rows:
        output = dict(row)
        output['_adapter_original'] = row
        for target, source_key in mapping.items():
            value = get(row, source_key)
            if target == 'image_path' and isinstance(value, str) and value.strip():
                value = value.replace('\\', '/')
                if not value.startswith(('http://', 'https://', 'data:')):
                    for item in path_mappings or []:
                        prefix = item['from'].replace('\\', '/').rstrip('/')
                        if value == prefix or value.startswith(prefix + '/'):
                            value = str(Path(item['to']).expanduser() / value[len(prefix):].lstrip('/'))
                            break
                    image = Path(value).expanduser()
                    if not image.is_absolute():
                        image = input_path.parent / image
                    value = str(image.resolve())
            output[target] = value
        converted.append(output)
    folder.mkdir(parents=True, exist_ok=True)
    if normalized.exists():
        raise ValueError('Partial import exists without manifest; choose a new directory')
    with normalized.open('x', encoding='utf-8') as stream:
        json.dump(converted, stream, ensure_ascii=False, indent=2)
    meta = {'source_identity': identity, 'mapping': mapping, 'records': len(rows),
            'normalized_sha256': digest(normalized),
            'note': 'Every row retained. References/labels stay in source and are not passed as pipeline input.'}
    with manifest.open('x', encoding='utf-8') as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=2)
    return normalized, meta
