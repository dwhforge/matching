#!/usr/bin/env python3
"""Acquisition adapters and real-data benchmark through existing AssistedPlan API.
No source-specific logic in the matching crate. Python 3.10+; duckdb optional.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import io
import zipfile
from html.parser import HTMLParser
from urllib.request import urlopen, Request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / 'fixtures/real'
CASES = {
    'A': ('LNG pricing disclosures', 'Exchange product specifications', 'Identify an outright futures product referencing the contractual variable price benchmark. Exclude basis spreads, unrelated benchmarks and options; do not infer full hedge suitability.'),
    'C': ('Gas pipeline shipper names as filed in FERC 549B', 'Gas market respondents in FERC 552', 'Identify the same legal entity, not an affiliate, pipeline agent or parent. Ignore formatting and legal form abbreviations only when consistent.'),
    'D': ('EQR buyer names as reported', 'Legal entity reference names', 'Identify the same legal entity, not an affiliate or parent. Preserve material distinctions; uncertain identity needs review.'),
    'RU-C': ('Наименования поставщиков из ЕИС', 'Справочник юридических лиц РФ', 'То же юридическое лицо, не филиал, не материнская или дочерняя компания. Учитывать существенные различия в названиях.'),
    'RU-D': ('Наименования российских организаций из отраслевого реестра', 'Канонические наименования юридических лиц', 'То же юридическое лицо, не группа компаний. Не смешивать разные юридические лица со схожими наименованиями.'),
    'RU-A': ('Описания предметов закупок ГСМ', 'Спецификации биржевых нефтепродуктов', 'Совместимость вида топлива, марки, экологического класса, сезонности и явно заданных условий поставки. Не утверждать эквивалентность при недостатке данных.'),
    'RU-A-GRADE': ('Наименования предметов закупок ГСМ', 'Биржевые марки нефтепродуктов', 'Сопоставить только марку бензина и экологический класс. Не учитывать базис поставки и стандарт; совпадение марки не означает совместимость договора.'),
    'B': ('Exchange product specifications from ICE', 'Exchange product specifications from CME', 'Identify functionally equivalent instruments: same benchmark, instrument type, delivery and settlement economics; do not equate a basis spread and outright future.'),
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stable_id(source, *values):
    return source + ':' + hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()[:24]


def write_records(out, records, metadata):
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.with_suffix('.meta.json').exists():
        raise ValueError(f'refusing to overwrite {out}')
    rows = {}
    for row in records:
        key = row['id']
        if key in rows and rows[key] != row:
            raise ValueError(f'conflicting record ID: {key}')
        rows[key] = row
    if not rows:
        raise ValueError('empty dataset')
    with out.open('x', encoding='utf-8', newline='\n') as f:
        for key in sorted(rows):
            f.write(json.dumps(rows[key], ensure_ascii=False) + '\n')
    dump(out.with_suffix('.meta.json'), dict(metadata, records=len(rows), sha256=digest(out)))


def import_csv(args):
    """Keep original text and IDs; no semantic normalization or fuzzy gold."""
    fields = dict(x.split('=', 1) for x in args.field)
    if 'label' not in fields or any(not k or not v for k, v in fields.items()):
        raise ValueError('require --field label=SOURCE_COLUMN')
    if len(fields) != len(args.field):
        raise ValueError('duplicate field mapping')
    required = set(fields.values()) | set(args.key_column) | ({args.oracle_column} if args.oracle_column else set())
    def records():
        with args.input.open(encoding=args.encoding, newline='') as f:
            reader = csv.DictReader(f, delimiter=args.delimiter)
            if not reader.fieldnames or not required <= set(reader.fieldnames):
                raise ValueError(f'missing columns {required - set(reader.fieldnames or [])}; actual: {reader.fieldnames}')
            for n, row in enumerate(reader, 2):
                if None in row or any(row.get(k) is None for k in required):
                    raise ValueError(f'malformed row {n}')
                if not row[fields['label']].strip():
                    continue
                vals = {k: row[v] if row[v].strip() else None for k, v in fields.items()}
                key = [row[c] for c in args.key_column] or list(vals.values())
                if args.key_column and not all(x.strip() for x in key):
                    raise ValueError(f'missing key on row {n}')
                yield dict(id=stable_id(args.source, *key), fields=vals,
                           oracle_id=row[args.oracle_column].strip() if args.oracle_column else '',
                           source=args.source_url)
    write_records(args.out, records(), dict(source=args.source_url, input_sha256=digest(args.input), mapping=fields,
                  oracle_namespace=args.oracle_namespace, acquisition='local CSV export'))


def eqr(args):
    import duckdb
    if not re.fullmatch(r'20\d{2}q[1-4]', args.quarter):
        raise ValueError('quarter must look like 2025q3')
    table = 'core_ferceqr__' + args.table
    url = f'https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/ferceqr/{table}/{args.quarter}.parquet'
    source = str(args.local) if args.local else url
    con = duckdb.connect()
    try:
        if not args.local:
            con.execute('INSTALL httpfs; LOAD httpfs')
        cols = [r[0] for r in con.execute('DESCRIBE SELECT * FROM read_parquet(?)', [source]).fetchall()]
        options = ['buyer_company_name', 'customer_company_name', 'buyer_name', 'customer_name']
        col = args.column or next((x for x in options if x in cols), None)
        if col not in cols:
            raise ValueError(f'choose --column from actual parquet schema: {cols}')
        quoted = '"' + col.replace('"', '""') + '"'
        cur = con.execute(f'SELECT CAST({quoted} AS VARCHAR), count(*) FROM read_parquet(?) WHERE {quoted} IS NOT NULL AND trim(CAST({quoted} AS VARCHAR)) <> \'\' GROUP BY 1 ORDER BY 1', [source])
        def records():
            while batch := cur.fetchmany(10000):
                for name, count in batch:
                    yield dict(id=stable_id('eqr-buyer', name), fields={'label':name}, oracle_id='', source=url, occurrences=count)
        write_records(args.out, records(), dict(source=url, quarter=args.quarter, table=table, column=col,
             input_sha256=digest(args.local) if args.local else None, acquisition='PUDL parquet; mutable remote quarter, archive output for replay'))
    finally:
        con.close()


GLEIF = 'https://www.gleif.org/en/lei-data/gleif-golden-copy/download-the-golden-copy/'
CBR = 'https://www.cbr.ru/banking_sector/credit/FullCoList/'


def gleif_records(path, countries):
    """Read only required CSV columns and report progress during the global scan."""
    countries = set(countries)
    def parse(f):
        reader = csv.reader(f)
        header = next(reader, [])
        required = ('LEI', 'Entity.LegalName', 'Entity.LegalAddress.Country',
                    'Entity.RegistrationAuthority.RegistrationAuthorityID',
                    'Entity.RegistrationAuthority.RegistrationAuthorityEntityID')
        missing = set(required) - set(header)
        if missing:
            raise ValueError(f'unexpected Golden Copy headers: missing {missing}')
        lei, name, country, authority, entity_id = (header.index(k) for k in required)
        last = max(lei, name, country, authority, entity_id)
        counts = dict.fromkeys(sorted(countries), 0)
        total = 0
        for total, row in enumerate(reader, 1):
            if len(row) <= last:
                raise ValueError(f'malformed Golden Copy CSV row {total + 1}')
            c = row[country]
            if c in countries and row[name] and row[lei]:
                ogrn = row[entity_id].strip() if c == 'RU' and row[authority] == 'RA000499' else ''
                if not re.fullmatch(r'\d{13}', ogrn): ogrn = ''
                counts[c] += 1
                yield c, dict(id='lei:'+row[lei], fields={'label':row[name]}, oracle_id=ogrn, source=GLEIF)
            if total % 100000 == 0:
                print(f'GLEIF: scanned {total:,}; selected {counts}', file=sys.stderr, flush=True)
        print(f'GLEIF: scan complete, {total:,} rows; selected {counts}', file=sys.stderr, flush=True)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            candidates = [i for i in z.infolist() if i.filename.lower().endswith('.csv') and not i.is_dir()]
            if len(candidates) != 1: raise ValueError('expected exactly one Level 1 CSV in ZIP')
            print(f'GLEIF: reading {candidates[0].filename} ({candidates[0].file_size:,} uncompressed bytes)', file=sys.stderr, flush=True)
            with z.open(candidates[0]) as f, io.TextIOWrapper(f, encoding='utf-8-sig', newline='') as txt:
                yield from parse(txt)
    else:
        with path.open(encoding='utf-8-sig', newline='') as f:
            yield from parse(f)


def gleif_metadata(countries, sha):
    return dict(source=GLEIF, countries=countries, oracle_namespace='RU:EGRUL:OGRN' if countries == ['RU'] else None,
                input_sha256=sha, acquisition='local Level 1 Golden Copy archive; legal address country filter, all entity statuses')


def gleif(args):
    sha = digest(args.input)
    write_records(args.out, (row for _, row in gleif_records(args.input, args.country)), gleif_metadata(args.country, sha))


def gleif_split(args):
    """Create separate country snapshots from a single scan of an immutable archive."""
    destinations = {}
    for spec in args.output:
        country, sep, path = spec.partition('=')
        if not sep or not re.fullmatch(r'[A-Z]{2}', country) or not path or country in destinations:
            raise ValueError('use one --output COUNTRY=PATH per country')
        destinations[country] = Path(path)
    paths = [p.resolve() for p in destinations.values()]
    all_paths = paths + [p.with_suffix('.meta.json') for p in paths]
    if len(set(all_paths)) != len(all_paths): raise ValueError('duplicate output paths')
    for p in all_paths:
        if p.exists(): raise ValueError(f'refusing to overwrite {p}')
    print('GLEIF: calculating archive SHA-256', file=sys.stderr, flush=True)
    sha = digest(args.input)
    groups = {c: [] for c in destinations}
    for c, row in gleif_records(args.input, groups):
        groups[c].append(row)
    if any(not rows for rows in groups.values()):
        raise ValueError(f'empty country datasets: {[c for c, rows in groups.items() if not rows]}')
    for c, out in destinations.items():
        write_records(out, groups.pop(c), gleif_metadata([c], sha))
        print(f'GLEIF: saved {out}', file=sys.stderr, flush=True)


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__();self.tables=[];self.table=None;self.row=None;self.cell=None
    def handle_starttag(self,tag,attrs):
        if tag=='table' and self.table is None:self.table=[]
        elif tag=='tr' and self.table is not None:self.row=[]
        elif tag in ('td','th') and self.row is not None:self.cell=[]
    def handle_data(self,data):
        if self.cell is not None:self.cell.append(data)
    def handle_endtag(self,tag):
        if tag in ('td','th') and self.cell is not None and self.row is not None:
            self.row.append(' '.join(''.join(self.cell).split()));self.cell=None
        elif tag=='tr' and self.row is not None and self.table is not None:
            self.table.append(self.row);self.row=None
        elif tag=='table' and self.table is not None:
            self.tables.append(self.table);self.table=None


def cbr(args):
    if args.input:
        raw=args.input.read_bytes()
    else:
        with urlopen(Request(CBR,headers={'User-Agent':'dwhforge-matching research benchmark/0.10'}),timeout=90) as response:
            raw=response.read(32*1024*1024+1)
        if len(raw)>32*1024*1024:raise ValueError('CBR page exceeds size limit')
    parser=TableParser();parser.feed(raw.decode(args.encoding))
    matches=[]
    for table in parser.tables:
        for n,row in enumerate(table):
            if 'ОГРН' in row and 'Наименование' in row:
                matches.append((table[n+1:],row.index('ОГРН'),row.index('Наименование')));break
    if len(matches)!=1:raise ValueError('expected one CBR table containing ОГРН and Наименование')
    table,oi,ni=matches[0]
    def records():
        for row in table:
            if len(row)<=max(oi,ni):continue
            ogrn=row[oi];name=row[ni]
            if not re.fullmatch(r'\d{13}',ogrn) or not name:continue
            yield dict(id=stable_id('cbr-bank',ogrn),fields={'label':name},oracle_id=ogrn,source=CBR)
    write_records(args.out,records(),dict(source=CBR,input_sha256=hashlib.sha256(raw).hexdigest(),oracle_namespace='RU:EGRUL:OGRN',acquisition='CBR credit institution list HTML; all listed statuses'))


def load_records(path):
    meta = json.loads(path.with_suffix('.meta.json').read_text(encoding='utf-8'))
    if meta['sha256'] != digest(path):
        raise ValueError(f'snapshot checksum mismatch: {path}')
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows or len(rows) != meta['records'] or len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'invalid record manifest: {path}')
    schema = set(rows[0]['fields'])
    if 'label' not in schema or any(set(r['fields']) != schema or not r['fields']['label'] or not r.get('source') or any(v is not None and not isinstance(v, str) for v in r['fields'].values()) for r in rows):
        raise ValueError(f'invalid fields or missing provenance: {path}')
    return rows, meta


def oracle_labels(left, right):
    """Only same explicitly declared identifier namespace. Nonintersection is unknown."""
    index = defaultdict(list)
    for row in right:
        if row.get('oracle_id'):
            index[row['oracle_id']].append(row['id'])
    return {r['id']: dict(expected_ids=index[r['oracle_id']], dangerous_ids=[],
                         evidence='Shared verified registry identifier (withheld from matcher)', complete=False)
            for r in left if r.get('oracle_id') and r['oracle_id'] in index}


def validate_labels(labels, left, right):
    if not isinstance(labels, dict):
        raise ValueError('labels must be object keyed by LEFT ID')
    lids, rids = {r['id'] for r in left}, {r['id'] for r in right}
    for key, val in labels.items():
        p, n = val['expected_ids'], val['dangerous_ids']
        if key not in lids or not isinstance(p, list) or not isinstance(n, list) or len(set(p)) != len(p) or len(set(n)) != len(n) or set(p)&set(n) or not (set(p)|set(n)) <= rids or not val.get('evidence') or not isinstance(val.get('complete'), bool):
            raise ValueError(f'invalid adjudication: {key}')
        if not p and not n and not val['complete']:
            raise ValueError(f'unknown label is not a negative: {key}')


def scoring(result, labels):
    """Count known positives and known negatives independently, never infer negatives."""
    rows = result['predictions']
    seen = {r['left']['id'] for r in rows}
    known = [r for r in rows if r['left']['id'] in labels]
    positive = [r for r in known if labels[r['left']['id']]['expected_ids']]
    def ids(row, key):
        return [x['right_id'] for x in (row['ranking']['candidates'] if key == 'rank' else row['retrieval']['shortlist'])]
    def hit(row, k, key):
        return bool(set(ids(row, key)[:k]) & set(labels[row['left']['id']]['expected_ids']))
    def bad(row):
        label = labels[row['left']['id']]; top = ids(row, 'rank')[:1]
        return bool(set(top) & set(label['dangerous_ids'])) or bool(top and label['complete'] and not set(top)&set(label['expected_ids']))
    green = [r for r in rows if r['ranking']['corridor'] == 'green']
    green_known_wrong = sum(bad(r) for r in green if r['left']['id'] in labels)
    green_known_correct = sum(hit(r,1,'rank') for r in green if r['left']['id'] in labels)
    return dict(queries=len(rows), labeled=len(known), unlabeled=len(seen)-len(known), positive_queries=len(positive),
                hit_at_1=sum(hit(r,1,'rank') for r in positive), hit_at_5=sum(hit(r,5,'rank') for r in positive),
                any_gold_retrieved=sum(hit(r,None,'retrieval') for r in positive),
                total_known_gold_pairs=sum(len(labels[r['left']['id']]['expected_ids']) for r in positive),
                known_gold_pairs_retrieved=sum(len(set(ids(r,'retrieval')) & set(labels[r['left']['id']]['expected_ids'])) for r in positive),
                known_gold_pairs_top5=sum(len(set(ids(r,'rank')[:5]) & set(labels[r['left']['id']]['expected_ids'])) for r in positive),
                complete_queries=sum(labels[r['left']['id']]['complete'] for r in known),
                known_wrong_top1=sum(bad(r) for r in known), green=len(green), green_known_wrong=green_known_wrong,
                green_known_correct=green_known_correct, green_unjudged=len(green)-green_known_correct-green_known_wrong,
                retrieval_ms=sum(r['retrieval_ns'] for r in rows)/1e6, ranking_ms=sum(r['ranking_ns'] for r in rows)/1e6,
                index_build_ms=result['index_build_ns']/1e6, model_load_ms=result['model_load_ns']/1e6)


def run(args):
    from assisted_fixtures import group, rec, sem, query
    from assisted_bench import compile_group, snapshot_for, rust
    left, lm = load_records(args.left); right, rm = load_records(args.right)
    labels = json.loads(args.labels.read_text(encoding='utf-8')) if args.labels else {}
    if args.oracle:
        namespace = lm.get('oracle_namespace')
        if not namespace or namespace != rm.get('oracle_namespace'):
            raise ValueError('oracle requires same explicit registry namespace on both snapshots')
        labels = {**oracle_labels(left,right), **labels}
    validate_labels(labels,left,right)
    # Sample across all LEFT, not just known matches. RIGHT remains intact.
    left = sorted(left, key=lambda r: hashlib.sha256((args.seed+'\0'+r['id']).encode()).digest())[:args.limit]
    if not left: raise ValueError('empty sample')
    if args.out.exists(): raise ValueError('refusing to overwrite result directory')
    args.out.mkdir(parents=True)
    dump(args.out/'input-manifest.json', dict(left=lm,right=rm,case=args.case,seed=args.seed,limit=args.limit,selected=[r['id'] for r in left],gold_origin='manual adjudication and/or explicitly shared IDs'))
    dump(args.out/'labels.json', {r['id']:labels[r['id']] for r in left if r['id'] in labels})
    description = CASES[args.case]
    ls,rs=sorted(left[0]['fields']),sorted(right[0]['fields'])
    control = [sem(ls,rs,description[2])]
    # Only model-visible fields cross into Rust; source/registry IDs remain outside.
    g=group(args.case,*description,ls,rs,control,[rec(r['id'],**r['fields']) for r in right],
            [query(rec(r['id'],**r['fields']),labels.get(r['id'],{}).get('expected_ids',[]),labels.get(r['id'],{}).get('dangerous_ids',[])) for r in left])
    g['snapshot']['revision']=rm['sha256']
    dump(args.out/'fixture.json',g)
    statuses=[]; summaries=[]; review=defaultdict(set)
    for mode in args.mode:
        dest=args.out/mode;dest.mkdir()
        try:
            plan=compile_group(g,dest,args.cli.resolve(),mode)
            suite=dict(plan=plan,right=g['right'],queries=g['queries'],snapshot=snapshot_for(g,plan),scale=0)
            dump(dest/'suite.json',suite)
        except Exception as exc:
            statuses.append(dict(mode=mode,status='BLOCKED',error=str(exc)));continue
        for method in args.method:
            try:
                result=rust(args.cli.resolve(),['assisted',dest/'suite.json',method],timeout=args.timeout,resources=dest/f'{method}-resources.txt')
                if result.get('llm_calls') != 0 or len(result['predictions'])!=len(left) or {r['left']['id'] for r in result['predictions']}!={r['id'] for r in left}:
                    raise ValueError('runtime LLM or incomplete query results')
                universe={r['id'] for r in right}
                for row in result['predictions']:
                    retrieved=[r['right_id'] for r in row['retrieval']['shortlist']]; ranked=[r['right_id'] for r in row['ranking']['candidates']]
                    if len(retrieved)!=len(set(retrieved)) or len(ranked)!=len(set(ranked)) or set(retrieved)!=set(ranked) or not set(ranked)<=universe:
                        raise ValueError('invalid retrieval/ranking IDs')
                dump(dest/f'{method}.json',result)
                for row in result['predictions']:
                    if not labels.get(row['left']['id'],{}).get('complete'):
                        review[row['left']['id']].update(c['right_id'] for c in row['ranking']['candidates'])
                summaries.append(dict(mode=mode,method=method,**scoring(result,labels)))
                statuses.append(dict(mode=mode,method=method,status='OK'))
            except Exception as exc:
                statuses.append(dict(mode=mode,method=method,status='FAILED',error=str(exc)))
    dump(args.out/'status.json',statuses);dump(args.out/'metrics.json',summaries)
    lmap={r['id']:r for r in left};rmap={r['id']:r for r in right}
    dump(args.out/'review.json',[dict(left=lmap[i], candidates=[rmap[j] for j in sorted(js)], existing_label=labels.get(i), status='NEEDS_INDEPENDENT_ADJUDICATION') for i,js in sorted(review.items())])
    dump(args.out/'qualification.json',dict(status='NOT_QUALIFIED',reason='Real-source diagnostic; independent sealed labels and acceptance required'))
    return int(any(s['status']!='OK' for s in statuses))


def main():
    p=argparse.ArgumentParser(description=__doc__); subs=p.add_subparsers(dest='cmd',required=True)
    a=subs.add_parser('columns');a.add_argument('input',type=Path);a.add_argument('--encoding',default='utf-8-sig');a.add_argument('--delimiter',default=',')
    a=subs.add_parser('import-csv');a.add_argument('input',type=Path);a.add_argument('out',type=Path);a.add_argument('--source',required=True);a.add_argument('--source-url',required=True);a.add_argument('--field',action='append',required=True);a.add_argument('--key-column',action='append',default=[]);a.add_argument('--oracle-column');a.add_argument('--oracle-namespace');a.add_argument('--encoding',default='utf-8-sig');a.add_argument('--delimiter',default=',')
    a=subs.add_parser('eqr');a.add_argument('quarter');a.add_argument('out',type=Path);a.add_argument('--table',choices=['contracts','transactions'],default='contracts');a.add_argument('--local',type=Path);a.add_argument('--column')
    a=subs.add_parser('gleif');a.add_argument('input',type=Path);a.add_argument('out',type=Path);a.add_argument('--country',action='append',required=True)
    a=subs.add_parser('gleif-split');a.add_argument('input',type=Path);a.add_argument('--output',action='append',required=True)
    a=subs.add_parser('cbr');a.add_argument('out',type=Path);a.add_argument('--input',type=Path);a.add_argument('--encoding',default='utf-8-sig')
    a=subs.add_parser('run');a.add_argument('case',choices=CASES);a.add_argument('left',type=Path);a.add_argument('right',type=Path);a.add_argument('out',type=Path);a.add_argument('--labels',type=Path);a.add_argument('--oracle',action='store_true');a.add_argument('--cli',type=Path,default=ROOT/'target/release/matching-test-cli');a.add_argument('--limit',type=int,default=200);a.add_argument('--seed',default='real-v1');a.add_argument('--mode',action='append',choices=['control','llm']);a.add_argument('--method',action='append',choices=['deterministic','fuzzy','jw-with-constraints','frida','frida-case','fuzzy-case','fuzzy-case-min','fuzzy-case-condition','fuzzy-qwen-plain','fuzzy-qwen-instruct','fuzzy-reranker','frida-reranker']);a.add_argument('--timeout',type=int,default=3600)
    args=p.parse_args()
    if args.cmd=='columns':
        with args.input.open(encoding=args.encoding,newline='') as f: print(json.dumps(next(csv.reader(f,delimiter=args.delimiter)),ensure_ascii=False,indent=2));return 0
    if args.cmd=='import-csv':
        if bool(args.oracle_column)!=bool(args.oracle_namespace):p.error('oracle column and namespace must be supplied together')
        import_csv(args);return 0
    if args.cmd=='eqr':eqr(args);return 0
    if args.cmd=='gleif':gleif(args);return 0
    if args.cmd=='gleif-split':gleif_split(args);return 0
    if args.cmd=='cbr':cbr(args);return 0
    if args.limit<=0 or args.timeout<=0:p.error('limit and timeout must be positive')
    args.mode=list(dict.fromkeys(args.mode or ['control']));args.method=list(dict.fromkeys(args.method or ['deterministic','fuzzy','jw-with-constraints']))
    if 'control' not in args.mode:p.error('control mode required')
    return run(args)

if __name__=='__main__':sys.exit(main())
