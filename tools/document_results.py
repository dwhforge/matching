#!/usr/bin/env python3
"""Render reproducible human-readable reports from saved benchmark evidence; no inference."""
import argparse
import collections
import csv
import hashlib
import json
import statistics
from pathlib import Path

METHODS = {
    'facts-only': ('—', 'Только точные предикаты, справочники и известные факты; неизвестная связь → REVIEW.'),
    'fuzzy': ('—', 'Нормализация строк, Jaccard по множествам символьных триграмм с ^/$; точное непустое совпадение = 1; условие не используется.'),
    'model2vec': ('model2vec', 'Статические embeddings Model2Vec; cosine; условие не используется.'),
    'frida': ('frida', 'FRIDA ONNX embeddings; cosine; условие не используется.'),
    'qwen-plain': ('embedding', 'Qwen3-Embedding-0.6B, сырой вектор последнего токена; cosine без инструкции.'),
    'qwen-instruct': ('embedding', 'Qwen3-Embedding-0.6B; cosine(E(prompt(x,c)), E(prompt(y,c))).'),
    'case-sentence': ('embedding', 'CASE sentence-oriented: cosine(E(prompt(x,c)) − E(base(c)), E(prompt(y,c)) − E(base(c))).'),
    'case-condition': ('embedding', 'CASE condition-oriented: та же формула, но условие в Query, запись в Condition.'),
    'qwen-reranker': ('reranker', 'Qwen3-Reranker-0.6B: sigmoid(logit_yes − logit_no); для эквивалентности минимум двух направлений, для relation — LEFT → RIGHT.')
}
CONDITIONAL_GROUPS = {
    'switch': ('Условное сходство', 'Может ли один и тот же набор записей давать MATCH и REJECT при изменении условия? Сравниваем направление изменения score и конечное решение.'),
    'ambiguity': ('Недостаточность данных', 'Модель должна воздерживаться от решения, если значимый аспект не указан или неоднозначен.'),
    'economic': ('Экономическая деятельность', 'Различаем операцию и объект деятельности, в том числе продажи и производство.'),
    'finance': ('Финансовые показатели', 'Проверяем смысловую эквивалентность с учётом существенных финансовых атрибутов.'),
    'futures': ('Финансовые инструменты', 'Различаем контракты, сроки и другие существенные атрибуты.'),
    'organization': ('Организации', 'Различаем юридические лица, группы и подразделения.'),
    'reference': ('Reference benchmark', 'Дополнительный контрольный корпус; оценка по его сохранённой разметке.')
}
COMPOSITE_GROUPS = {
    'code_normalization': ('Нормализация кодов', 'Разные системы кодов и языковые aliases должны указывать на один canonical ID; неизвестные или неоднозначные значения не доказывают равенство.'),
    'name_region': ('Название компании + регион', 'Проверяем независимое сравнение названия и обязательного региона.'),
    'hard_conflict': ('Конфликт обязательных полей', 'Несовместимый обязательный атрибут должен блокировать MATCH независимо от похожести текста.'),
    'known_parent': ('Известная родительская компания', 'Направленная связь из предоставленного справочника фактов, с ключом подразделение + регион.'),
    'unknown_parent': ('Неизвестная родительская компания', 'Нейросеть может предложить кандидата, но неизвестная принадлежность остаётся REVIEW.'),
    'missing_evidence': ('Недостаточность составных данных', 'Отсутствующие или неоднозначные значения не должны приводить к автоматическому MATCH.'),
    'exact_and_region': ('Идентификатор + регион', 'Точное сравнение идентификатора и нормализованного региона.'),
    'single_field_parent': ('Подразделение по одному полю', 'Связь, ключ которой не требует региона.'),
    'known_hierarchy': ('Известная иерархия', 'Направленная классификация по предоставленным фактам.'),
    'unknown_hierarchy': ('Неизвестная иерархия', 'Семантический score не является доказанным фактом принадлежности.'),
    'directionality': ('Направление связи', 'Связь LEFT → RIGHT не обязана быть верна в обратном направлении.'),
    'ambiguous_candidates': ('Неоднозначные кандидаты', 'Совместимость отдельных пар не гарантирует однозначность выбора юридического лица; итог панели проверяется отдельно.')
}


def read_json(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def read_csv(path, delimiter=','):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def cell(x):
    if x is None or x == '':
        return '—'
    if isinstance(x, (dict, list)):
        x = json.dumps(x, ensure_ascii=False, sort_keys=True)
    return str(x).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('|', '&#124;').replace('\r\n', '\n').replace('\r', '\n').replace('\n', '<br>')


def table(headers, rows):
    return ['| ' + ' | '.join(map(cell, headers)) + ' |', '|' + '|'.join('---' for _ in headers) + '|'] + ['| ' + ' | '.join(map(cell, r)) + ' |' for r in rows] + ['']


def fmt(x, scale=1, digits=4):
    return '—' if x is None or x == '' else f'{float(x)/scale:.{digits}f}'


def fraction(a, b):
    return f'{a}/{b}' if a is not None and b is not None and str(b) != '0' else '—'


def write(out, name, lines):
    (out / name).write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8')
    return name


def code(obj):
    return ['```json', json.dumps(obj, ensure_ascii=False, indent=2), '```', '']


def record(x):
    if isinstance(x, str):
        return x
    return f"ID={x.get('id', '?')}; " + '; '.join(f"{k} [{v['type']}]={json.dumps(v.get('value'), ensure_ascii=False)}" for k, v in x.get('fields', {}).items())


def quality(rows):
    c = collections.Counter((r['expected'], r['predicted']) for r in rows)
    return [sum(c[l,l] for l in ('match','reject','review')), len(rows), *[fraction(c[l,l], sum(v for (a,b),v in c.items() if a==l)) for l in ('match','reject','review')], sum(v for (a,b),v in c.items() if b=='match' and a!='match'), sum(v for (a,b),v in c.items() if b=='reject' and a!='reject')]


def method_config(root, family, methods, modes):
    lines = ['## Средства и параметры', '', 'Настройки ниже относятся к исполнителю этого семейства тестов. `—` означает отсутствие значения, а не нулевое значение.', '']
    identities = read_json(root/family/'model-identities.json', {})
    rows = []
    for method in methods:
        key, desc = METHODS.get(method, ('—', 'См. зафиксированные параметры метода.'))
        ident = identities.get(key, {})
        rows.append([method, desc, ident.get('source') or ident.get('path'), ident.get('sha256'), fmt(ident.get('bytes'), 2**20, 1)])
    lines += table(['Метод', 'Преобразование / scoring', 'Источник весов', 'SHA-256 набора', 'MiB'], rows)
    lines += ['Qwen в стенде 0.9.1: ONNX, 1024 компоненты embedding, last-token pooling; лимит 512 токенов без тихого обрезания. Кеш — по точному prompt (или по паре, условию и направлению для reranker); лимит 20 000 записей. Настройки CPU — в [environment.txt](../environment.txt).', '', '### Шаблоны условных запросов', '', 'Обозначения: `x` — запись, `c` — условие. CASE вычитает baseline **до** cosine, без предварительной L2-нормализации. Источник: [LivNLP/CASE](https://github.com/LivNLP/CASE/blob/main/llm_encoders.py).', '', '```text', 'Instruction: Instruct: Compare texts only with respect to: {c}\\nQuery: {x}', 'CASE sentence: Instruct : Retrieve semantically similar texts to a given Query, under the given Condition Query : {x}\\nCondition : {c}', 'CASE condition: Instruct : Retrieve semantically similar texts to a given Query, under the given Condition Query : {c}\\nCondition : {x}', 'CASE baseline: Instruct : Retrieve semantically similar texts Query : {c}', 'Reranker equality: Judge whether Query and Document denote the same value under this condition only: {c}. Answer no if the required value differs or evidence is insufficient.', 'Reranker directed: Judge whether the directed relation from Query to Document holds: {c}. Answer no if the relation does not hold or there is insufficient evidence.', '```', '', '### Фактические пороги', '', 'Порог MATCH выбирается на validation так, чтобы исключить все нематчевые метки; порог REJECT — симметрично для отрицательных меток. Если безопасный порог не найден, соответствующее решение отключается. В противном случае при score между порогами — REVIEW. Это не гарантия отсутствия ошибок на test. В composite-плане пороги применяются только к semantic score, а не к точным фактам.', '']
    vals=[]
    for m in methods:
        for mode in modes:
            p=root/family/m/(f'{mode}-thresholds.json' if mode else 'thresholds.json')
            t=read_json(p)
            if t is not None: vals.append([m, mode or 'conditional', fmt(t.get('match_min'),digits=9), fmt(t.get('reject_max'),digits=9)])
    lines += table(['Метод','Режим','MATCH ≥','REJECT ≤'],vals)
    return lines


def perf_section(root,family):
    lines=['## Производительность всего семейства', '', 'Измерения относятся к полному cold/warm проходу, а не к отдельному поднабору. Wall — время прохода без загрузки модели и калибровки; RSS и CPU time — всего процесса и не суммируются между фазами. Пропуск счётчика inference означает, что он не измерен.', '']
    rows=read_csv(root/family/'performance.csv')
    lines+=table(['Метод','Режим','Фаза','Wall, ms','P95, ms','Inference','Cache hits','Load, ms','Calibration, ms','Peak RSS, MiB','CPU user, s','CPU system, s'],([r['approach'],r.get('mode','conditional'),r['phase'],fmt(r['wall_ns'],1e6,3),fmt(r['p95_ns'],1e6,3),r.get('native_inference_calls'),r.get('cache_hits'),fmt(r['model_load_ns'],1e6,3),fmt(r['validation_ns'],1e6,3),fmt(r.get('process_peak_rss_kb'),1024,1),r.get('process_user_seconds'),r.get('process_system_seconds')] for r in rows))
    lines+=['Полные счётчики по стадиям сохранены в `summary.json` каждого метода; ресурсы процесса — `resources.txt`.', '']
    return lines


def status_section(root,family):
    rows=read_csv(root/family/'status.csv')
    gates=read_json(root/family/'qualification.json',[])
    return ['## Статус выполнения и квалификация','', 'OK означает выполнение, а не пригодность алгоритма к production.', '']+table(['Метод','Статус','Секунды','Ошибка'],([r['approach'],r['status'],fmt(r.get('seconds'),digits=2),r.get('error')] for r in rows))+table(['Метод','Режим','Квалификация','Невыполненные критерии'],([r['approach'],r.get('mode','conditional'),r['status'],', '.join(k for k,v in r.get('criteria',{}).items() if not v)] for r in gates))


def grouped_report(root,out,family,files):
    suite=read_json(root/family/'suite.json')
    if suite is None:
        files.append(write(out,f'{family}.md',[f'# {family}: BLOCKED','','В архиве отсутствует suite.json. Эксперимент не выполнен или прерван до формирования набора. См. [batch-status.tsv](../batch-status.tsv).']))
        return False
    cond=family=='conditional'
    group_key='domain' if cond else 'slice'
    modes=[''] if cond else ['composite','flat']
    metadata=CONDITIONAL_GROUPS if cond else COMPOSITE_GROUPS
    methods=[r['approach'] for r in read_csv(root/family/'status.csv')]
    predictions={}
    expected={r['id'] for r in suite['cases'] if r['split']=='test'}
    incomplete=[]
    for m in methods:
        for mode in modes:
            if m=='facts-only' and mode=='flat': continue
            p=root/family/m/(f'{mode}-cold.json' if mode else 'cold.json')
            data=read_json(p)
            if data is None:
                incomplete.append(f'{m}/{mode or family}')
                continue
            ids=[r['id'] for r in data]
            if set(ids)!=expected or len(ids)!=len(expected):
                incomplete.append(f'{m}/{mode or family}: неполный/дублированный набор')
                continue
            source={r['id']:r for r in suite['cases'] if r['split']=='test'}
            keys=('left','right','expected','condition') if cond else ('left','right','expected','plan')
            if any(any(r.get(k)!=source[r['id']].get(k) for k in keys) or r.get('predicted') not in ('match','reject','review') for r in data):
                incomplete.append(f'{m}/{mode or family}: несогласованность входа или метки')
                continue
            predictions[(m,mode)]={r['id']:r for r in data}
    groups=collections.defaultdict(list)
    for r in suite['cases']:
        if r['split']=='test':groups[r[group_key]].append(r)
    config=method_config(root,family,methods,modes)
    overview=[f'# {"Conditional Matching" if cond else "Composite Matching"} — результаты', '', 'Цель: '+('проверить управляемое смысловое сравнение без Teacher и дополнительного обучения.' if cond else 'проверить совместное исполнение структурных и семантических условий, использование справочников и подтверждённых фактов.'),'', f'Набор: {len(expected)} test; {sum(r["split"]=="validation" for r in suite["cases"])} validation. Эталонные метки заданы в fixture. Validation не входит в test.','', 'MATCH — подтверждённое совпадение по заданному критерию; REJECT — установленное различие; REVIEW — недостаточно оснований для автоматического решения.', '', '## Результаты по группам','']
    rows=[]
    for group,cases in sorted(groups.items()):
        title,goal=metadata.get(group,(group,'Проверка сохранённого набора и условий.'))
        name=f'{family}-{group}.md'
        rows.append([f'[{title}]({name})',len(cases),goal])
        lines=[f'# {title}', '', f'Семейство: **{family}**. Группа: `{group}`.', '', '## Цель и критерий проверки', '', goal, '', 'Успех: фактическое решение совпадает с эталонной меткой. REVIEW вместо REJECT не считается успехом.','', f'## Входные данные ({len(cases)} случаев)','', 'Все записи группы приведены ниже без выборочной фильтрации. ID связывает входы и результаты.', '']
        if cond:
            lines+=table(['ID','LEFT','RIGHT','Условие (точный текст)','Эталон','Язык','Срез','Критический тест'],([r['id'],r['left'],r['right'],r['condition'],r['expected'],r['lang'],r['slice'],r['critical']] for r in cases))
            if group=='switch':lines+=['Каждый switch_id содержит одну и ту же пару и две разные инструкции. Rank correct — score(MATCH) > score(REJECT) + 1e-7; decision correct — одновременно правильные MATCH и REJECT.','']
        else:
            lines+=table(['ID','LEFT','RIGHT','План','Эталон','Факт для диагностики'],([r['id'],record(r['left']),record(r['right']),r['plan'],r['expected'],r.get('relation_truth')] for r in cases))
            lines+=['## Правила сопоставления','','В composite все предикаты обязательны (AND); exact/canonical проверяются первыми; REJECT завершает оценку, REVIEW не даёт автоматического MATCH. Неизвестная relation остаётся REVIEW даже при высоком score. Flat получает только объединённый текст и flat_condition, не справочник и не факты.','', 'Точный план (JSON; порядок и параметры сохранены):','']
            lines+=code([p for p in suite['plans'] if p['id'] in {r['plan'] for r in cases}])
            lines+=['Исходный [справочник aliases и известных отношений](composite-inputs.md) — часть входа, не результат обучения.','']
        lines+=config
        lines+=['## Результат','', 'Ложный MATCH/REJECT здесь включает ошибку на эталонном REVIEW. В старом quality.csv некоторые метрики разделены на дополнительные столбцы.', '']
        q=[]; detail=[]; errors=[]; switch=[]
        for (m,mode), data in predictions.items():
            rs=[data[r['id']] for r in cases]; a,n,ma,re,rv,fm,fr=quality(rs)
            q.append([m,mode or family,f'{a}/{n}',ma,re,rv,fm,fr])
            if cond and group=='switch':
                gs=collections.defaultdict(list)
                for r in rs:gs[r['switch_id']].append(r)
                rank=decision=0; gaps=[]
                for pair in gs.values():
                    x=next(r for r in pair if r['expected']=='match');y=next(r for r in pair if r['expected']=='reject'); gap=x['score']-y['score'];gaps.append(gap);rank+=gap>1e-7;decision+=x['predicted']=='match' and y['predicted']=='reject'
                switch.append([m,f'{rank}/{len(gs)}',f'{decision}/{len(gs)}',fmt(statistics.mean(gaps))])
            for r in rs:
                evidence=fmt(r['score'],digits=6) if cond else '; '.join(f"#{e['predicate']} {e['source']}: {e['decision']}"+(f" (score={fmt(e['score'],digits=6)})" if e.get('score') is not None else '') for e in r['evidence'])
                row=[r['id'],m,mode or family,r['expected'],r['predicted'],evidence,'PASS' if r['expected']==r['predicted'] else 'FAIL'];detail.append(row)
                if row[-1]=='FAIL':errors.append(row)
        lines+=table(['Метод','Режим','Верно','MATCH','REJECT','REVIEW','Ложный MATCH','Ложный REJECT'],q)
        if switch:lines+=table(['Метод','Rank correct','Decision correct','Средний signed gap'],switch)
        if not predictions or incomplete:lines+=['**Неполный запуск:** '+(', '.join(incomplete) or 'нет сохранённых результатов'), '']
        if q:
            lines+=['### Интерпретация','', f'Из {len(q)} конфигураций безошибочно воспроизвели все эталонные решения {sum(x[2]==f"{len(cases)}/{len(cases)}" for x in q)}. Ошибки и воздержания видны ниже; высокий score не доказывает эквивалентность. Успешность на этом наборе не гарантирует перенос на новые данные.', '']
            if switch:
                best=max(int(x[1].split('/')[0]) for x in switch)
                leaders=', '.join(x[0] for x in switch if int(x[1].split('/')[0])==best)
                best_decision=max(int(x[2].split('/')[0]) for x in switch)
                lines+=['Ранжирование двух условий и принятие дискретного решения — разные способности. Сравнивать их следует раздельно.', '', f'Лучшее ранжирование: {leaders}, {best}/{len(cases)//2}. Полностью правильное переключение: максимум {best_decision}/{len(cases)//2}.', '']
            elif not cond:
                base=next((x for x in q if x[0]=='facts-only'),None)
                if base:
                    winners=[x[0] for x in q if x[1]=='composite' and int(x[2].split('/')[0])>int(base[2].split('/')[0])]
                    lines+= [f'Baseline без нейросети: {base[2]}. Методы, превысившие этот результат: '+(', '.join(winners) if winners else 'нет')+'. Это сравнение точности на данном срезе, а не доказательство статистически значимого выигрыша.','']
            if errors:
                lines+=['### Диагностические примеры ошибок','', 'Ниже реальные ошибки (не дополнительные тесты). Сначала показываются ложные автоматические решения, затем REVIEW вместо ожидаемого решения.','']
                examples=sorted(errors,key=lambda r: r[4]=='review')[:5]
                by_id={r['id']:r for r in cases}
                lines+=table(['ID','LEFT','RIGHT','Метод','Режим','Ожидание','Получено','Score / evidence'],([r[0],record(by_id[r[0]]['left']),record(by_id[r[0]]['right']),r[1],r[2],r[3],r[4],r[5]] for r in examples))
        lines+=['### Все фактические результаты по случаям','']+table(['ID','Метод','Режим','Ожидание','Получено','Score / evidence','Статус'],detail)
        lines+=['## Воспроизводимость','', f'[Входной набор](../{family}/suite.json) · [Метрики](../{family}/quality.csv) · [Параметры и производительность семейства]({family}.md) · [Статус](../{family}/status.csv).','', 'Метрики этого раздела рассчитаны по сохранённым cold predictions. Время для отдельного среза в 0.9.1 не измерялось; не подменяется средним временем всего набора.']
        files.append(write(out,name,lines))
    overview+=table(['Группа','Случаев','Цель'],rows)
    overview+=['## Калибровочные данные','', 'Это не тестовые результаты. Они использованы для определения порогов; фактические per-case validation scores в 0.9.1 не сохранялись.','']+table(['ID','LEFT','RIGHT','Условие / план','Эталон'],([r['id'],record(r['left']),record(r['right']),r.get('condition',r.get('plan')),r['expected']] for r in suite['cases'] if r['split']=='validation'))
    overview+=config+status_section(root,family)+perf_section(root,family)
    if incomplete:overview+=['**Неполные результаты:** '+', '.join(incomplete),'']
    if not cond:overview+=['Дополнительные документы: [Справочники и факты](composite-inputs.md), [Выбор кандидатов](composite-panels.md), [Feedback](composite-feedback.md), [Масштабирование](composite-blocking.md).','']
    files.append(write(out,f'{family}.md',overview))
    if not cond: composite_extras(root,out,suite,files)
    return bool(methods) and bool(predictions) and not incomplete and all(r['status']=='OK' for r in read_csv(root/family/'status.csv'))


def composite_extras(root,out,suite,files):
    folder=root/'composite'
    files.append(write(out,'composite-inputs.md',['# Справочные входные данные','','Цель: использовать переданные host-справочники как доказательство, отдельно от нейросетевого сходства. Данные синтетические, не официальная НСИ. В 0.9.1 нет SCD2/validity.','', '## Полный каталог aliases','']+table(['Namespace','Alias','Canonical ID'],([r['namespace'],r['alias'],r['id']] for r in suite['aliases']))+['## Полный набор известных фактов','']+table(['План','LEFT','RIGHT','Факт'],([r['plan'],record(r['left']),record(r['right']),r['decision']] for r in suite['facts']))+['Точные правила и результаты: [Composite Matching](composite.md).','']))
    cases={r['id']:r for r in suite['cases']}
    lines=['# Выбор единственного кандидата','','Цель: отделить совместимость пары от идентификации конкретного ID. Для полного набора кандидатов MATCH только если ровно один MATCH и нет REVIEW; REJECT если все REJECT; иначе REVIEW.','', '## Входы и ожидаемые результаты','']
    for p in suite['panels']:
        lines += [f"### {p['id']}", '', f"Ожидание: {p['expected']} / {p['target']}", '']+table(['ID','LEFT','RIGHT','План','Эталон пары'],([i,record(cases[i]['left']),record(cases[i]['right']),cases[i]['plan'],cases[i]['expected']] for i in p['cases']))
    rs=read_json(folder/'panels.json',[])
    lines+=['## Выходы','']+table(['Метод','Режим','Панель','Решения по кандидатам','Ожидание','Фактический выбор','Статус'],([r['approach'],r['mode'],r['id'],r['candidates'],f"{r['expected']} / {r['target']}",r['resolution'],'PASS' if (r['resolution']['decision'],r['resolution']['target'])==(r['expected'],r['target']) else 'FAIL'] for r in rs))+['Параметры scorer и пороги: [Composite Matching](composite.md). [Машинный результат](../composite/panels.json).']
    files.append(write(out,'composite-panels.md',lines))
    lines=['# Сохранение подтверждённых связей','','Цель: сохранить подтверждение пользователя, перезагрузить состояние и проверить изоляцию по canonical-региону. Используется RelationStore без нейросети и без обучения на эталонных метках.','', '## Входные данные и операция обновления','']
    for f in suite['feedback']:
        lines+=code(f['fact'])+table(['ID','LEFT','RIGHT','План','Эталон после reload'],([r['id'],record(r['left']),record(r['right']),r['plan'],r['expected']] for r in f['tests']))
    rs=read_json(folder/'feedback.json',[])
    lines+=['## Результат','']+table(['Метод','ID','До','После','Эталон','Evidence после','Update + reload, ms','Статус'],([r['approach'],r['id'],r['before']['decision'],r['after']['decision'],r['expected'],r['after']['evidence'],fmt(r['update_and_reload_ns'],1e6,3),'PASS' if r['before']['decision']=='review' and r['after']['decision']==r['expected'] else 'FAIL'] for r in rs))+['Время update+reload повторено для всех проверок одного обновления; не суммировать. [Машинный результат](../composite/feedback.json).']
    files.append(write(out,'composite-feedback.md',lines))
    lines=['# Масштабирование: canonical blocking','','Цель: сократить набор кандидатов по обязательному региону, не потеряв неопределённые записи. Это не benchmark нейросетевого поиска.','', 'Вход: 100 000 синтетических RIGHT с ID 0…99999; код региона `i mod 100` (три цифры), каждая 1000-я запись имеет неизвестный регион. 100 пар aliases `Region i` ↔ трёхзначный код ↔ canonical ID. 20 запросов `Region 0`…`Region 19` и отдельный неизвестный LEFT.','', 'Правило: CanonicalBlockIndex возвращает bucket региона плюс неизвестные RIGHT; для неизвестного LEFT — все записи. Проверка: полный перебор `j % 1000 == 0 OR j % 100 == i`.','', '## Результаты','']
    rs=read_csv(folder/'blocking.csv');groups=collections.defaultdict(list)
    for r in rs:groups[r['approach']].append(r)
    lines+=table(['Метод процесса','RIGHT','Запросов','Совпало с перебором','Кандидатов min–max','Build ms','Median μs','Неизвестный LEFT'],([m,g[0]['catalog_size'],len(g),sum(r['parity']=='True' for r in g),f"{min(int(r['candidates']) for r in g)}–{max(int(r['candidates']) for r in g)}",fmt(g[0]['build_ns'],1e6,3),fmt(statistics.median(int(r['latency_ns']) for r in g),1e3,3),read_json(folder/m/'summary.json',{}).get('unknown_left_candidates')] for m,g in groups.items()))
    lines+=['## По каждому запросу','']+table(['Метод','Регион i','Кандидатов','Latency μs','Parity'],([r['approach'],r['query'],r['candidates'],fmt(r['latency_ns'],1e3,3),r['parity']] for r in rs))+['[Машинный результат](../composite/blocking.csv).']
    files.append(write(out,'composite-blocking.md',lines))


def generate(root):
    root=Path(root);out=root/'documents';out.mkdir(exist_ok=True)
    files=[];complete=[]
    for family in ('conditional','composite'):
        complete.append(grouped_report(root,out,family,files))
    batch=read_csv(root/'batch-status.tsv','\t')
    manifest={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*/suite.json'))}
    lines=['# Отчёт об эксперименте DWHForge Matching','',f'Запуск: `{root.name}`. Документы сформированы детерминированно по сохранённым артефактам, без повторного inference и без LLM.','', 'Цель исследования: проверить управляемое семантическое сходство и безопасное составное сопоставление с использованием точных данных, справочников и фактов.','', f'**Полнота исходных результатов: {"COMPLETE" if all(complete) and all(r["status"]=="OK" for r in batch) else "PARTIAL / FAILED"}.** Это статус выполнения, не научная квалификация.','', '## Содержание','']
    for name in sorted(files):
        title=(out/name).read_text(encoding='utf-8').splitlines()[0].removeprefix('# ')
        lines.append(f'- [{title}]({name})')
    if (root/'assisted'/'README.md').is_file():lines+=['- [Assisted Matching 0.10: отчёты по сценариям](../assisted/README.md)']
    lines+=['','## Сводный результат','', 'Сравниваются только сохранённые результаты. Все denominators — число случаев соответствующего набора; REVIEW не считается успешным MATCH/REJECT.','']
    for family in ('conditional','composite'):
        rows=[r for r in read_csv(root/family/'quality.csv') if r['slice']=='all']
        lines += [f'### {family}', '']
        lines += table(['Метод','Режим','Верно','False MATCH (исходная метрика)','False REJECT (исходная метрика)','Rank switching','Decision switching'],([r['approach'],r.get('mode','conditional'),fraction(r['correct'],r.get('total',r.get('n'))),r['false_match'],r['false_reject'],fraction(r.get('switch_rank_correct'),r.get('switch_groups')),fraction(r.get('switch_decision_correct'),r.get('switch_groups'))] for r in rows))
        gates=read_json(root/family/'qualification.json',[])
        lines += [f'Квалификация PASS_DIAGNOSTIC: {sum(r["status"]=="PASS_DIAGNOSTIC" for r in gates)}/{len(gates)}. См. [{family}.md]({family}.md) для критериев и параметров.', '']
    lines+=['','## Выполнение шагов','']+table(['Шаг','Статус','Секунды'],([r['step'],r['status'],r['seconds']] for r in batch))+['## Воспроизводимость','', 'SHA-256 точных входных наборов:','']+table(['Вход','SHA-256'],manifest.items())+['[Среда выполнения](../environment.txt) · [Cargo.lock](../Cargo.lock) · [Журнал запуска](../batch-status.tsv).','', 'Ограничения: небольшие диагностические наборы, часть примеров уже использовалась ранее; не production qualification. В 0.9.1 планы предоставлены fixtures, а не скомпилированы LLM; справочники статические. Неизвестные значения не следует трактовать как доказанное различие.']
    write(out,'README.md',lines)
    return all(complete)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('result_dir',type=Path)
    args=parser.parse_args();raise SystemExit(0 if generate(args.result_dir) else 1)
