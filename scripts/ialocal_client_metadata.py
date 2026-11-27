#!/usr/bin/env python3
"""Read the selected model's actual client contract; never silently use another."""
import json
import os
import sys
import urllib.request


def model_metadata(base_url, model_id):
    request = urllib.request.Request(base_url.rstrip('/') + '/models', headers={
        'Authorization': 'Bearer ' + os.environ.get('NEXTLM_QWEN38_API_KEY', 'local')})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            rows = json.load(response)['data']
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f'IALocal: arranca el modelo antes de abrir el cliente ({base_url}). {error}')
    row = next((m for m in rows if m.get('id') == model_id), None)
    if row is None or row.get('active') is False or row.get('loaded') is False or row.get('state', 'ready') != 'ready':
        raise SystemExit(f'IALocal: {model_id} no está cargado en {base_url}.')
    return metadata_from_row(row)


def metadata_from_row(row):
    model_id = row['id']
    configured = int(os.environ.get('NEXTLM_CLIENT_CONTEXT_WINDOW') or
                     os.environ.get('NEXTLM_CODEX_CONTEXT_WINDOW') or 131072)
    context = int(row.get('context_length') or row.get('max_model_len') or
                  row.get('context_window') or (row.get('meta') or {}).get('n_ctx') or configured)
    context = min(context, configured) if os.environ.get('NEXTLM_CLIENT_CONTEXT_WINDOW') else context
    output = min(65536, max(1024, context // 2))
    if row.get('max_output_tokens') or row.get('max_completion_tokens'):
        output = min(output, max(1024, int(row.get('max_output_tokens') or row.get('max_completion_tokens'))))
    if model_id == 'clover-35b-a3b' and row.get('owned_by') in {'nace', 'kapitsa'}:
        output = min(context, int(row.get('max_output_tokens') or
                                  row.get('max_completion_tokens') or context))
    efforts = row.get('reasoning_efforts') or ['low', 'medium', 'high', 'xhigh']
    if row.get('owned_by') != 'ijah' and ('qwen38-27b' in model_id.lower() or 'Qwen3.8' in model_id):
        efforts = [e for e in efforts if e != 'high']
        if 'xhigh' not in efforts:
            efforts.append('xhigh')
    if 'GLM-5.3' in model_id:
        efforts = [e for e in efforts if e in {'high', 'max'}] or ['high', 'max']
    requested = os.environ.get('NEXTLM_CLIENT_REASONING_EFFORT', 'high')
    rank = ['off', 'on', 'low', 'medium', 'high', 'xhigh', 'max']

    def mapped(level):
        if level in {'off', 'none'}:
            return 'off' if 'off' in efforts else (None if 'GLM-5.3' in model_id else 'none')
        if 'GLM-5.3' in model_id and level in {'minimal', 'low'}:
            return None
        level = 'low' if level == 'minimal' else level
        if level in efforts:
            return level
        index = rank.index(level) if level in rank else rank.index('high')
        return next((e for e in rank[index:] if e in efforts), None) or next(
            (e for e in reversed(rank[1:index]) if e in efforts), None)

    effort = mapped(requested) or ('high' if 'GLM-5.3' in model_id else 'medium')
    modalities = row.get('input_modalities') or (row.get('architecture') or {}).get('input_modalities') or ['text']
    return dict(model=model_id, context=context, output=output,
                reserve=min(20000, max(1024, context // 4)),
                vision='image' in modalities, efforts=efforts, effort=effort,
                kapitsa=row.get('owned_by') in {'nace', 'kapitsa'},
                thinking_map={level: mapped(level) for level in
                              ['off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']})


if __name__ == '__main__':
    data = model_metadata(sys.argv[1], sys.argv[2])
    if '--fields' in sys.argv:
        print(data['context'], data['output'], int(data['vision']), data['effort'], sep='\t')
    else:
        print(json.dumps(data))
