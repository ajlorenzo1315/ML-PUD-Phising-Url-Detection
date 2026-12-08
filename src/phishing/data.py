"""Offline URL ingestion. Never fetch observations as network addresses."""
import hashlib
import ipaddress
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import numpy as np
import pandas as pd


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def domain(host):
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    if host.endswith('.example'):
        return '.'.join(host.split('.')[-2:])
    from phishing.psl import PSL
    parts = PSL(host)
    return f'{parts.domain}.{parts.suffix}' if parts.domain and parts.suffix else host


_extract = None


def normalize(url):
    from phishing.url_utils import normalize_url
    result = normalize_url(url)
    return result['url_normalized'], result['domain_group']


def read_table(path):
    path = Path(path)
    if path.suffix == '.parquet':
        return pd.read_parquet(path)
    if path.suffix in ('.xlsx', '.xls'):
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def standardize(root, source, spec):
    rows, rejected = [], []
    for file in spec['files']:
        path = root / file['path']
        df = read_table(path)
        for col in ('url', 'label'):
            if file[col] not in df:
                raise ValueError(f'{path}: missing {file[col]}')
        mapping = file['label_map']
        for i, row in enumerate(df.to_dict('records')):
            try:
                if pd.isna(row[file['url']]):
                    raise ValueError('missing URL')
                url = str(row[file['url']])
                key = str(row[file['label']]).strip()
                if key not in mapping and key.endswith('.0'): key = key[:-2]
                if key not in mapping:
                    raise ValueError('unmapped label: ' + key)
                y = int(mapping[key])
                if y not in (0, 1):
                    raise ValueError('label must be binary')
                norm, group = normalize(url)
                date = row.get(file.get('date', ''), None)
                split = file.get('split', 'unspecified')
                if 'split_column' in file:
                    split = str(row[file['split_column']]).lower()
                rows.append(dict(sample_id=digest(f'{source}:{file["path"]}:{i}'), url=url, normalized_url=norm, url_hash=digest(norm), domain_group=group, label=y, source=source, source_split=split, collection_date=date))
            except (ValueError, UnicodeError) as exc:
                rejected.append({'source':source,'file':file['path'],'row':i,'reason':str(exc)})
    if not rows:
        raise ValueError(f'{source}: no valid observations')
    return pd.DataFrame(rows), pd.DataFrame(rejected, columns=['source','file','row','reason'])


def synthetic(n=600, seed=42):
    """Artificial .example URLs. Labels and patterns are intentionally correlated."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        y = int(rng.random() < .42)
        source = f'synthetic_{i%3}'
        host = f'domain-{rng.integers(0, max(30,n//5))}.example'
        signal = rng.random() < (.75 if y else .22)
        path = ('/account/verify/' if signal else '/articles/') + str(rng.integers(0,n))
        url = ('http' if rng.random() < (.45 if y else .12) else 'https')+'://'+host+path
        if rng.random() < .12:
            url += '?id='+str(rng.integers(0,999999))
        norm, group = normalize(url)
        records.append(dict(sample_id=digest(f'demo:{seed}:{i}'),url=url,normalized_url=norm,url_hash=digest(norm),domain_group=group,label=y,source=source,source_split='test' if i>=int(n*.8) else 'train',collection_date=(pd.Timestamp('2024-01-01')+pd.Timedelta(hours=i)).isoformat()))
    return pd.DataFrame(records)


def clean(df, profile):
    if profile == 'baseline':
        return df.copy()
    if profile not in ('deduplicated','strict'):
        raise ValueError(profile)
    # Never remove an official test observation due to overlap with training.
    official = df['source_split'].eq('test')
    test = df[official]
    rest = df[~official]
    rest = rest[~rest.url_hash.isin(test.url_hash)]
    if profile == 'strict':
        conflicts = rest.groupby('url_hash').label.nunique()
        rest = rest[~rest.url_hash.isin(conflicts[conflicts>1].index)]
    rest = rest.drop_duplicates(['url_hash','label'])
    return pd.concat([rest,test]).sort_index()


def audit(df):
    counts = df.groupby(['source','label']).size().unstack(fill_value=0)
    overlaps = []
    for a, first in df.groupby('source'):
        for b, second in df.groupby('source'):
            overlaps.append(dict(source_a=a,source_b=b,url_overlap=len(set(first.url_hash)&set(second.url_hash)),domain_overlap=len(set(first.domain_group)&set(second.domain_group))))
    return counts, pd.DataFrame(overlaps), {'rows':len(df),'unique_urls':int(df.url_hash.nunique()),'unique_domains':int(df.domain_group.nunique()),'conflicting_urls':int((df.groupby('url_hash').label.nunique()>1).sum())}
