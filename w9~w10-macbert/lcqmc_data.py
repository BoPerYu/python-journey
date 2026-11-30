"""原始LCQMC train读取接口；不去重、不重排、不读取dev/test。"""
from pathlib import Path


def iter_train_rows(path):
    path = Path(path)
    if path.name != 'train.txt':
        raise ValueError('此入口只接受原始train.txt')
    with path.open(encoding='utf-8-sig') as handle:
        for number, line in enumerate(handle, 1):
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) != 3 or fields[2] not in ('0', '1') or not all(fields[:2]):
                raise ValueError(f'train第{number}行格式错误')
            yield {'pair_id': f'train:{number:06d}', 'source_line_1based': number,
                   'text_a': fields[0], 'text_b': fields[1], 'label': int(fields[2])}
