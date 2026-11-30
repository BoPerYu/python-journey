"""Standalone inference for a released frozen Qwen + trained PairHead package. No training."""
from pathlib import Path
import argparse
import json
import hashlib


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def load_bundle(bundle, base_model=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from student_reranker_head import PairHead
    config=json.loads((bundle/'inference_config.json').read_text(encoding='utf-8'))
    base=Path(base_model) if base_model else bundle/'base_model'
    for name, expected in config['base_model_files'].items():
        if digest(base/name)!=expected:
            raise ValueError(f'Base model fingerprint mismatch: {name}')
    if digest(bundle/'head.pt')!=config['head_sha256']:
        raise ValueError('Head fingerprint mismatch')
    torch.set_num_threads(config['threads'])
    model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.float32)
    model.requires_grad_(False);model.eval()
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,padding_side='left')
    ids=[tokenizer.encode(t,add_special_tokens=False) for t in ('no','yes')]
    if any(len(x)!=1 for x in ids):raise ValueError('Expected single no/yes token')
    initial=model.get_output_embeddings().weight[[x[0] for x in ids]].detach().clone()
    head=PairHead(initial)
    head.load_state_dict(torch.load(bundle/'head.pt',map_location='cpu',weights_only=True))
    head.requires_grad_(False);head.eval()
    return config,tokenizer,model,head


def predict_pairs(loaded,pairs):
    import torch
    config,tokenizer,model,head=loaded
    results=[]
    for offset in range(0,len(pairs),config['batch_size']):
        group=pairs[offset:offset+config['batch_size']]
        texts=[]
        for row in group:
            messages=[{'role':'system','content':config['instruction']},
                      {'role':'query','content':row['s1']},{'role':'document','content':row['s2']}]
            texts.append(tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False))
        batch=tokenizer(texts,padding=True,truncation=False,add_special_tokens=False,return_tensors='pt')
        if batch['input_ids'].shape[1]>config['max_length']:
            raise ValueError('Input exceeds validated length; no silent truncation')
        with torch.inference_mode():
            features=model.model(**batch,use_cache=False,return_dict=True).last_hidden_state[:,-1,:]
            logits=head(features)
            probabilities=logits.softmax(-1)[:,1].tolist()
            labels=logits.argmax(-1).tolist()
        for row,label,prob in zip(group,labels,probabilities):
            results.append({'pair_id':row.get('pair_id'), 'prediction':label,'yes_probability':prob})
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-dir',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--base-model',type=Path,help='Use a separately downloaded, exact frozen checkpoint')
    parser.add_argument('--s1');parser.add_argument('--s2')
    parser.add_argument('--pairs-jsonl',type=Path,help='UTF-8 lines with s1/s2, optional pair_id; labels are not needed')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.pairs_jsonl:
        pairs=[json.loads(line) for line in args.pairs_jsonl.read_text(encoding='utf-8').splitlines() if line.strip()]
    elif args.s1 is not None and args.s2 is not None:
        pairs=[{'s1':args.s1,'s2':args.s2}]
    else:parser.error('Provide both --s1/--s2 or --pairs-jsonl')
    results=predict_pairs(load_bundle(args.bundle_dir,args.base_model),pairs)
    text=json.dumps(results,ensure_ascii=False,indent=2)+'\n'
    if args.output:
        with args.output.open('x',encoding='utf-8') as handle:handle.write(text)
    else:print(text)


if __name__=='__main__':main()
