"""Build public reports and offline/compact inference bundles from existing results; never train."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import requests

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'artifacts/reranker/20261127_cpu_f32_v1'
REPORTS=ROOT/'reports/reranker_train200_dev500_20261128'
STAGING=ROOT/'artifacts/releases/qwen-reranker-train200-20261128-v1'
REPO='Qwen/Qwen3-Reranker-0.6B'
BASE=ROOT.parent/'models/Qwen3-Reranker-0.6B'
TAG='qwen-reranker-train200-20261128-v1'


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as handle:
        json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False);handle.write('\n')


def build():
    REPORTS.mkdir(parents=True,exist_ok=False);STAGING.mkdir(parents=True,exist_ok=False)
    head=json.loads((RUN/'head_run/head_report.json').read_text(encoding='utf-8'))
    cache=json.loads((RUN/'cache.json').read_text(encoding='utf-8'))
    prep=json.loads((RUN/'preparation.json').read_text(encoding='utf-8'))
    assert sha(RUN/'head_run/head.pt')==head['head_sha256']
    assert sha(ROOT/'student_reranker_head.py')==head['student_source_sha256']
    assert sha(RUN/'cache.json')==head['cache_sha256']
    assert all(sha(BASE/n)==s for n,s in prep['model_files'].items())
    assert all(sha(RUN/n)==s for n,s in cache['cache_hashes'].items())
    for source,name in [(RUN/'head_run/head_report.json','head_report.json'),
                        (RUN/'head_run/dev_predictions.json','dev_predictions.json'),
                        (RUN/'preparation.json','preparation.json'),
                        (RUN/'cache.json','encoding_record.json')]:
        shutil.copy2(source,REPORTS/name)
    save(REPORTS/'environment.json',{'encoding':head['encoding_environment'],'fitting':head['fit_environment']})
    save(REPORTS/'training_config.json',{k:head[k] for k in ['train_pairs','dev_diagnostic_pairs','epochs','batch_size','optimizer','lr','weight_decay','seed','train_only']})
    with (REPORTS/'training_loss.csv').open('x',encoding='utf-8') as handle:
        handle.write('epoch,mean_train_loss\n')
        for i,value in enumerate(head['losses'],1):handle.write(f'{i},{value}\n')
    source=STAGING/'bundle';source.mkdir()
    for src,name in [(RUN/'head_run/head.pt','head.pt'),(ROOT/'predict_reranker.py','predict_reranker.py'),
                     (ROOT/'student_reranker_head.py','student_reranker_head.py')]:shutil.copy2(src,source/name)
    config={'model_repo':REPO,'revision':prep['revision'],'instruction':prep['instruction'],
            'head':'Linear(1024,2,bias=False)','head_sha256':head['head_sha256'],
            'base_model_files':prep['model_files'],'labels':['no','yes'],'max_length':512,
            'dtype':'float32','device':'cpu','threads':4,'batch_size':2,
            'extra_normalization':False,'test_evaluated':False}
    save(source/'inference_config.json',config)
    # Exact package versions of the original CPU run; Python 3.13.14 is recorded separately.
    (source/'requirements.txt').write_text('torch==2.15.0\ntransformers==5.22.1\nnumpy==2.5.4\ntokenizers==0.23.3\nsafetensors==0.8.0\nhuggingface-hub==2.4.0\n',encoding='utf-8')
    license_response=requests.get('https://www.apache.org/licenses/LICENSE-2.0.txt',timeout=30)
    license_response.raise_for_status();(source/'LICENSE-Qwen-Apache-2.0.txt').write_text(license_response.text,encoding='utf-8')
    (source/'NOTICE.txt').write_text(f'Frozen pretrained model: {REPO}\nRevision: {prep["revision"]}\nUpstream: https://huggingface.co/{REPO}\nLicense: Apache-2.0. Upstream weights and tokenizer files are redistributed unchanged.\nOnly a separate 2048-parameter task classification head was trained.\nNo affiliation with or endorsement by Qwen is claimed.\n',encoding='utf-8')
    model_card=requests.get(f'https://huggingface.co/{REPO}/raw/{prep["revision"]}/README.md',timeout=30)
    model_card.raise_for_status();(source/'UPSTREAM_MODEL_CARD.md').write_text(model_card.text,encoding='utf-8')
    text='''# Frozen Qwen Reranker + trained LCQMC classification head

This is the actual train200/dev500 experiment, not a full-backbone fine-tune.
The frozen Qwen checkpoint and independent trained head must both be loaded.
The original vocabulary output head alone does not reproduce the adapted 83.4% result.

## Run (CPU float32)

Original environment: Python 3.13.14, torch 2.15.0+cpu, Transformers 5.22.1.
Use the appropriate CPU PyTorch installation for your platform, then install requirements.txt.
The full offline ZIP includes base_model/. The compact ZIP omits it; download the exact
revision from inference_config.json and pass --base-model /path/to/checkpoint.
An API key or GPU is not required for local prediction once dependencies are installed.

```shell
python predict_reranker.py --s1 "怎么修改用户名？" --s2 "如何更改用户名？"
python predict_reranker.py --pairs-jsonl your_pairs.jsonl --output predictions.json
```

Each JSONL record needs s1 and s2 strings; pair_id is optional. Labels are not inputs.
Outputs contain prediction (0=no, 1=yes) and yes_probability. This probability-form score
is not a guarantee of correctness. Inputs longer than the validated 512-token policy fail
explicitly; there is no silent truncation. Input order remains s1=Query, s2=Document.

The reported 83.4% Accuracy / 0.833983 Macro-F1 is on an already-used fixed dev500,
not the original test. Original test, multiple seeds and expanded-data experiments
have not been performed. The trained head was implemented by the learner;
IO, packaging, inference runner and verification were prepared with AI assistance.
'''
    (source/'README.md').write_text(text,encoding='utf-8')
    for file in REPORTS.iterdir():
        if file.is_file():shutil.copy2(file,source/('report_'+file.name))
    assets={}
    for full in (False,True):
        name='qwen_reranker_lcqmc_full_offline.zip' if full else 'qwen_reranker_lcqmc_head.zip'
        target=STAGING/name
        with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
            for p in sorted(source.iterdir()):archive.write(p,p.name)
            if full:
                for n in sorted(prep['model_files']):
                    archive.write(BASE/n,'base_model/'+n,compress_type=zipfile.ZIP_STORED)
        with zipfile.ZipFile(target) as archive:assert archive.testzip() is None
        assert target.stat().st_size < 2*1024**3
        assets[name]={'bytes':target.stat().st_size,'sha256':sha(target)}
        print('BUNDLE_READY',name,target.stat().st_size,flush=True)
    save(STAGING/'SHA256SUMS.json',assets)
    save(REPORTS/'release_manifest.json',{'release_tag':TAG,'model_repo':REPO,'revision':prep['revision'],
         'head_sha256':head['head_sha256'],'assets':assets,
         'original_reports':{p.name:sha(p) for p in REPORTS.iterdir() if p.is_file()},
         'source_hashes':{n:sha(ROOT/n) for n in ['student_reranker_head.py','reranker_support.py','predict_reranker.py']},
         'base_model_files':prep['model_files']})
    print('REPORTS_AND_BUNDLES_READY',flush=True)


if __name__=='__main__':build()
