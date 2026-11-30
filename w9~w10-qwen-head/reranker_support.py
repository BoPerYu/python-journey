"""Frozen joint Qwen Reranker IO and feature extraction. No student training implementation."""
from pathlib import Path
import argparse
import json
import os
import platform
import time
from importlib.metadata import version

import numpy as np
from expanded_pipeline import candidate, require, save, read
from pipeline import sha, fingerprint_parameters

ROOT = Path(__file__).resolve().parent
REPO = 'Qwen/Qwen3-Reranker-0.6B'
REVISION = 'e61197ed45024b0ed8a2d74b80b4d909f1255473'
MODEL = ROOT.parent / 'models/Qwen3-Reranker-0.6B'
WEIGHT_SHA = '27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b'
INSTRUCTION = 'Determine whether the Query and the Document express the same meaning.'
MAX_LENGTH = 512


def versions():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': {p: version(p) for p in ('torch', 'numpy', 'transformers', 'tokenizers',
                         'huggingface-hub', 'safetensors')}}


def pair_messages(row):
    """Use the pinned checkpoint's own reranker template, not an invented chat wrapper."""
    return [{'role': 'system', 'content': INSTRUCTION},
            {'role': 'query', 'content': row['s1']},
            {'role': 'document', 'content': row['s2']}]


def prepare(out, model_dir, download_weights):
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '30'
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    patterns = ['*.json', '*.jinja', '*.txt']
    if download_weights:
        patterns.append('*.safetensors')
    snapshot_download(REPO, revision=REVISION, local_dir=model_dir, allow_patterns=patterns,
                      max_workers=2)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side='left')
    obj, _, path = candidate()
    rows = obj['train'] + obj['dev_diagnostic']
    texts = [tokenizer.apply_chat_template(pair_messages(row), tokenize=False,
                                         add_generation_prompt=False) for row in rows]
    require(all('<Query>:' in t and '<Document>:' in t and '<think>' in t for t in texts),
            'checkpoint template did not create joint reranker input')
    lengths = [len(x) for x in tokenizer(texts, add_special_tokens=False, truncation=False)['input_ids']]
    require(max(lengths) <= MAX_LENGTH, 'input exceeds 512; do not silently truncate')
    ids = {token: tokenizer.encode(token, add_special_tokens=False) for token in ('no', 'yes')}
    require(all(len(x) == 1 for x in ids.values()) and ids['no'] != ids['yes'], 'answer token mismatch')
    files = {str(p.relative_to(model_dir)).replace('\\', '/'): sha(p)
             for p in sorted(model_dir.rglob('*')) if p.is_file() and '.cache' not in p.parts}
    have_weights = files.get('model.safetensors') == WEIGHT_SHA
    if download_weights:
        require(have_weights, 'weight SHA256 mismatch')
    with (out / 'pair_inputs.jsonl').open('x', encoding='utf-8') as handle:
        for row, text, length in zip(rows, texts, lengths):
            handle.write(json.dumps({'pair_id': row['pair_id'], 'split': row['split'],
                                    'label': row['label'], 'text': text, 'tokens': length}, ensure_ascii=False)+'\n')
    save(out / 'preparation.json', {
        'status': 'PREPARED_WEIGHTS_VERIFIED' if have_weights else 'TOKENIZER_PREPARED_WEIGHTS_MISSING',
        'model_repo': REPO, 'revision': REVISION, 'model_files': files,
        'manifest_sha256': sha(path), 'pair_inputs_sha256': sha(out / 'pair_inputs.jsonl'),
        'instruction': INSTRUCTION, 'order': 's1=Query; s2=Document; no swap augmentation',
        'counts': {'train': 200, 'dev_diagnostic': 500}, 'label_order': ['no', 'yes'],
        'answer_token_ids': {k: v[0] for k, v in ids.items()},
        'max_tokens': max(lengths), 'length_percentiles': np.percentile(lengths, [0,50,90,100]).tolist(),
        'max_length_limit': MAX_LENGTH, 'truncation': False, 'padding_side': 'left',
        'add_special_tokens': False, 'environment': versions(), 'target_device': 'cpu',
        'target_dtype': 'float32', 'batch_size': 2,
        'feature': 'final normalized model hidden state at last prompt token; NO extra L2 normalization',
        'head_proposal': 'Linear(1024,2,bias=False) initialized from no/yes lm_head rows',
        'weights_downloaded': have_weights, 'actual_pair_encoding': False, 'actual_head_training': False,
        'diagnostic_evaluation': False, 'student_understanding': 'NOT_ASSESSED', 'test_opened': False,
        'teacher_final_acceptance': 'NOT_SPECIFIED', 'weekly_used_hours': None})
    print(f'PREPARATION_OK weights={have_weights} pairs=700 max_tokens={max(lengths)}', flush=True)


def read_prepared(out, model_dir):
    prep = read(out / 'preparation.json')
    require(prep['revision'] == REVISION and prep['instruction'] == INSTRUCTION, 'preparation drift')
    obj, _, manifest = candidate()
    require(prep['manifest_sha256'] == sha(manifest), 'manifest drift')
    require(prep['pair_inputs_sha256'] == sha(out / 'pair_inputs.jsonl'), 'prepared input drift')
    for name, digest in prep['model_files'].items():
        require(sha(model_dir / name) == digest, f'model file changed: {name}')
    require(sha(model_dir / 'model.safetensors') == WEIGHT_SHA, 'missing or changed weights')
    records = [json.loads(line) for line in (out / 'pair_inputs.jsonl').read_text(encoding='utf-8').splitlines()]
    require([(r['pair_id'], r['label']) for r in records] ==
            [(r['pair_id'], r['label']) for r in obj['train']+obj['dev_diagnostic']], 'row identity drift')
    return prep, records


def extract(out, model_dir, full, budget):
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    prep, rows = read_prepared(out, model_dir)
    require(prep['environment'] == versions(), 'environment changed; create a separate run')
    require(not (out / ('cache.json' if full else 'probe.json')).exists(), 'output already exists')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    print('LOAD frozen Reranker CPU float32', flush=True)
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.float32)
    model.requires_grad_(False)
    model.eval()
    load_seconds = time.perf_counter()-start
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side='left')
    require(model.config.hidden_size == 1024 and model.get_output_embeddings().bias is None, 'head contract mismatch')
    require(all(p.dtype == torch.float32 and p.device.type == 'cpu' for p in model.parameters()), 'runtime mismatch')
    token_ids = [prep['answer_token_ids'][k] for k in ('no','yes')]
    initial = model.get_output_embeddings().weight[token_ids].detach().clone()
    require(initial.shape == (2,1024), 'initial head shape mismatch')
    before = fingerprint_parameters(model)

    def batch_features(items, native_check=False):
        batch = tokenizer([r['text'] for r in items], padding=True, truncation=False,
                          add_special_tokens=False, return_tensors='pt')
        require(batch['input_ids'].shape[1] <= MAX_LENGTH and
                bool(batch['attention_mask'][:,-1].all()), 'tokenization/padding drift')
        with torch.inference_mode():
            h = model.model(**batch, use_cache=False, return_dict=True).last_hidden_state[:,-1,:]
            logits = torch.nn.functional.linear(h, initial)
            if native_check:
                native = model(**batch, use_cache=False, logits_to_keep=1).logits[:,-1,token_ids]
                torch.testing.assert_close(logits, native, rtol=1e-4, atol=1e-4)
        return h.cpu().numpy().copy(), logits.cpu().numpy().copy()

    # Short probe uses only train; include the longest train text, no dev selection/tuning.
    longest = max(range(200), key=lambda i: rows[i]['tokens'])
    probe_ids = list(dict.fromkeys(list(range(7)) + [longest]))
    start = time.perf_counter()
    features, scores = batch_features([rows[i] for i in probe_ids[:2]], native_check=True)
    for offset in range(2, len(probe_ids), 2):
        batch_features([rows[i] for i in probe_ids[offset:offset+2]])
    probe_seconds = time.perf_counter()-start
    estimate = probe_seconds/len(probe_ids)*700
    report = {'status': 'FROZEN_JOINT_PROBE_OK', 'load_seconds': load_seconds,
              'probe_seconds': probe_seconds, 'probe_ids': probe_ids,
              'estimate_700_seconds': estimate, 'estimate_is_not_full_run': True,
              'feature_shape': list(features.shape), 'logit_shape': list(scores.shape),
              'native_no_yes_projection_equal': True, 'environment': versions(),
              'device': 'cpu', 'parameter_dtype': 'float32', 'threads': 4,
              'attention_implementation': model.config._attn_implementation,
              'preparation_sha256': sha(out / 'preparation.json'), 'test_opened': False,
              'actual_head_training': False, 'diagnostic_evaluation': False}
    if full:
        previous = read(out / 'probe.json')
        require(previous['preparation_sha256'] == report['preparation_sha256'] and
                previous['environment'] == versions(), 'probe drift')
        require(max(estimate, previous['estimate_700_seconds'])*1.5 <= budget, 'timing exceeds budget')
        chunks, logits = [], []
        start = time.perf_counter()
        with (out / 'encoding_progress.jsonl').open('x', encoding='utf-8') as log:
            for offset in range(0, len(rows), 2):
                require(time.perf_counter()-start < budget, 'encoding budget exhausted; no completed cache')
                h, s = batch_features(rows[offset:offset+2])
                chunks.append(h); logits.append(s)
                if offset % 20 == 0:
                    log.write(json.dumps({'rows': offset+len(h), 'seconds': time.perf_counter()-start})+'\n')
                    log.flush()
                    print(f'ENCODE {offset+len(h)}/700', flush=True)
        report.update(status='FROZEN_JOINT_CACHE_READY', encode_seconds=time.perf_counter()-start,
                      rows=[{'pair_id': r['pair_id'], 'split': r['split'], 'label': r['label']} for r in rows])
        for name, array in [('pair_features.npy',np.concatenate(chunks)),
                            ('native_logits.npy',np.concatenate(logits)),
                            ('initial_weight.npy',initial.cpu().numpy())]:
            require(np.isfinite(array).all(), 'non-finite cache')
            with (out / name).open('xb') as f:
                np.save(f, array, allow_pickle=False)
        report['cache_hashes'] = {n: sha(out/n) for n in ('pair_features.npy','native_logits.npy','initial_weight.npy')}
    after = fingerprint_parameters(model)
    require(before == after and all(not p.requires_grad and p.grad is None for p in model.parameters()), 'freeze failed')
    report.update(frozen_before=before, frozen_after=after, all_requires_grad_false=True, all_grad_none=True)
    save(out / ('cache.json' if full else 'probe.json'), report)
    print(f"{report['status']} probe_seconds={probe_seconds:.2f} estimate700={estimate:.1f}s", flush=True)


def fit(out):
    """Outer orchestration only; training and head implementation belong to the student."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    from student_reranker_head import PairHead, train_one_epoch
    from pipeline import is_pending
    require(not any(is_pending(f) for f in (PairHead.__init__, PairHead.forward, train_one_epoch)),
            'STUDENT_CORE_PENDING: read RERANKER_RUN.md; no head training has occurred')
    cache = read(out / 'cache.json')
    require(cache['status'] == 'FROZEN_JOINT_CACHE_READY' and cache['all_grad_none'] and
            cache['all_requires_grad_false'] and cache['frozen_before'] == cache['frozen_after'], 'cache incomplete')
    require(cache['preparation_sha256'] == sha(out / 'preparation.json'), 'preparation drift')
    obj, _, manifest = candidate()
    require(read(out / 'preparation.json')['manifest_sha256'] == sha(manifest), 'manifest drift')
    rows = obj['train'] + obj['dev_diagnostic']
    require(cache['rows'] == [{'pair_id': r['pair_id'], 'split': r['split'], 'label': r['label']} for r in rows], 'row drift')
    for name, digest in cache['cache_hashes'].items():
        require(sha(out/name) == digest, f'cache hash mismatch: {name}')
    x = np.load(out/'pair_features.npy', allow_pickle=False)
    native = np.load(out/'native_logits.npy', allow_pickle=False)
    w = np.load(out/'initial_weight.npy', allow_pickle=False)
    require(x.shape == (700,1024) and x.dtype == np.float32 and np.isfinite(x).all(), 'feature contract mismatch')
    require(native.shape == (700,2) and w.shape == (2,1024), 'score/weight shape mismatch')
    result = out/'head_run'
    require(not result.exists(), 'head output exists; use a separate experiment, no overwrite')
    torch.set_num_threads(4); torch.manual_seed(42)
    head = PairHead(torch.from_numpy(w.copy()))
    all_x = torch.from_numpy(x.copy())
    y = torch.tensor([r['label'] for r in rows], dtype=torch.long)
    head.eval()
    with torch.no_grad():
        torch.testing.assert_close(head(all_x), torch.from_numpy(native), rtol=1e-4, atol=1e-4)
    before = {n: p.detach().clone() for n,p in head.named_parameters()}
    require(sum(p.numel() for p in head.parameters()) == 2048, 'proposal is a bias-free 1024-to-2 linear head')
    loader = DataLoader(TensorDataset(all_x[:200], y[:200]), batch_size=16, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0)
    losses = []
    result.mkdir()
    for epoch in range(20):
        loss = train_one_epoch(head, loader, optimizer)
        require(isinstance(loss, float) and np.isfinite(loss), 'epoch must return finite float loss')
        losses.append(loss)
        print(f'EPOCH {epoch+1}/20 train_loss={loss:.6f}', flush=True)
    require(any(not torch.equal(before[n],p.detach()) for n,p in head.named_parameters()), 'head did not change')
    head.eval()
    with torch.no_grad():
        logits = head(all_x[200:])
        prob = logits.softmax(-1)[:,1].cpu().numpy()
        pred = logits.argmax(-1).cpu().numpy()
        train_pred = head(all_x[:200]).argmax(-1).cpu().numpy()
    torch.save(head.state_dict(), result/'head.pt')
    reloaded = PairHead(torch.from_numpy(w.copy()))
    reloaded.load_state_dict(torch.load(result/'head.pt', weights_only=True))
    reloaded.eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(all_x[200:]), logits)
    for name, digest in cache['cache_hashes'].items():
        require(sha(out/name) == digest, 'training modified frozen cache')
    save(result/'dev_predictions.json', [{'pair_id':r['pair_id'], 'label':r['label'],
              'prediction':int(p), 'yes_probability':float(q)} for r,p,q in zip(rows[200:],pred,prob)])
    native_pred = native[200:].argmax(-1)
    labels = y[200:].numpy()
    save(result/'head_report.json', {'status':'TRAINED_HEAD_DIAGNOSTIC_COMPLETE', 'train_pairs':200,
         'dev_diagnostic_pairs':500, 'losses':losses, 'epochs':20, 'batch_size':16,
         'optimizer':'AdamW', 'lr':1e-4, 'weight_decay':0, 'seed':42, 'train_only':True,
         'train_accuracy':float(accuracy_score(y[:200].numpy(),train_pred)),
         'train_macro_f1':float(f1_score(y[:200].numpy(),train_pred,average='macro',zero_division=0)),
         'native_train_accuracy':float(accuracy_score(y[:200].numpy(),native[:200].argmax(-1))),
         'native_train_macro_f1':float(f1_score(y[:200].numpy(),native[:200].argmax(-1),average='macro',zero_division=0)),
         'native_accuracy':float(accuracy_score(labels,native_pred)),
         'native_macro_f1':float(f1_score(labels,native_pred,average='macro',zero_division=0)),
         'accuracy':float(accuracy_score(labels,pred)),
         'macro_f1':float(f1_score(labels,pred,average='macro',zero_division=0)),
         'confusion_labels_0_1':confusion_matrix(labels,pred,labels=[0,1]).tolist(),
         'encoding_environment':cache['environment'], 'fit_environment':versions(),
         'cache_sha256':sha(out/'cache.json'), 'student_source_sha256':sha(ROOT/'student_reranker_head.py'),
         'runner_sha256':sha(Path(__file__)), 'head_sha256':sha(result/'head.pt'),
         'student_interpretation':'PENDING','student_understanding':'NOT_ASSESSED','test_opened':False})
    print('TRAINED_HEAD_DIAGNOSTIC_COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['prepare','probe','cache','fit'], required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, default=MODEL)
    parser.add_argument('--download-weights', action='store_true')
    parser.add_argument('--max-encode-seconds', type=float, default=900)
    args = parser.parse_args()
    allowed = (ROOT / 'artifacts/reranker').resolve()
    out = args.output_dir.resolve()
    require(out.is_relative_to(allowed) and out != allowed, 'use artifacts/reranker/<unique-run>')
    require(args.model_dir.resolve() == MODEL.resolve(), 'use the dedicated Reranker model directory')
    require(args.max_encode_seconds > 0, 'positive time budget required')
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'prepare':
        require(not (out / 'preparation.json').exists() and not (out / 'pair_inputs.jsonl').exists(), 'use a new run')
        prepare(out, args.model_dir, args.download_weights)
    elif args.stage == 'fit':
        fit(out)
    else:
        extract(out, args.model_dir, args.stage == 'cache', args.max_encode_seconds)


if __name__ == '__main__':
    main()
