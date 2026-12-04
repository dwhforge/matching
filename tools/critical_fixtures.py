"""Adversarial, synthetic 0.10 acceptance panels (not a sealed holdout).

Gold is *never* included in the metadata-only compilation request or LLM prompt.
No domain values or example pairs are supplied to the compiler.
"""
from assisted_fixtures import group, rec, query, sem, cat, alias, fact


def panels():
    # Sector membership is not lexical equivalence. No sector vocab enters
    # the plan; the target data itself is the only candidate universe.
    domains = [('gas-upstream',
      'Добыча природного газа',
      ['Natural gas extraction',
       'Газодобыча',
       'Эксплуатация добывающих газовых скважин',
       'Извлечение газа из залежей',
       'Промысловая добыча газа',
       'Газовые промыслы добыча',
       'Добывающий актив природный газ',
       'Production from natural gas wells',
       'Разработка газовых месторождений']),
     ('gas-transmission',
      'Магистральная транспортировка природного газа',
      ['Mainline natural gas transportation',
       'Перекачка газа по магистральному газопроводу',
       'Оператор магистральных газопроводов',
       'Транспорт газа по ЕСГ',
       'Магистральный трубопроводный транспорт газа',
       'Диспетчеризация магистральной перекачки газа',
       'Gas transmission pipeline operation',
       'Транспортировка газа на большие расстояния',
       'Эксплуатация магистрального газопровода']),
     ('gas-distribution',
      'Распределение природного газа',
      ['Local natural gas distribution',
       'Распределение газа по сетям',
       'Газораспределительная организация',
       'Эксплуатация распределительных газопроводов',
       'Подключение потребителей к распределительным газовым сетям',
       'Городские сети газоснабжения',
       'Доставка газа потребителям по низконапорным сетям',
       'Local gas distribution network',
       'Распределительный газопровод']),
     ('gas-storage',
      'Подземное хранение природного газа',
      ['Underground gas storage',
       'Эксплуатация подземного хранилища газа',
       'Закачка газа в ПХГ',
       'Отбор газа из ПХГ',
       'Хранение газа в подземном резервуаре',
       'Сезонное подземное хранение газа',
       'Газохранилище подземное',
       'Operation of underground natural gas storage',
       'Подземное резервирование природного газа']),
     ('gas-processing',
      'Переработка природного газа',
      ['Natural gas processing plant',
       'Газопереработка',
       'Выделение этана из природного газа',
       'Газоперерабатывающий завод',
       'Очистка и фракционирование газового сырья',
       'Получение ШФЛУ на ГПЗ',
       'Gas fractionation processing',
       'Промышленная переработка природного газа',
       'Извлечение ценных компонентов газа на заводе']),
     ('lng-liquefaction',
      'Сжижение природного газа',
      ['LNG liquefaction',
       'Производство СПГ',
       'Завод сжижения газа',
       'Охлаждение природного газа до жидкой фазы',
       'LNG export liquefaction plant',
       'Технологическая линия сжижения метана',
       'Сжиженный природный газ производство',
       'Gas liquefaction train',
       'Производственный комплекс СПГ']),
     ('lng-regasification',
      'Регазификация СПГ',
      ['LNG regasification',
       'Испарение СПГ на терминале',
       'Приёмный регазификационный терминал',
       'Перевод сжиженного природного газа в газообразное состояние',
       'FSRU regasification service',
       'Обратная газификация СПГ',
       'Терминал регазификации',
       'LNG vaporisation terminal',
       'Регазификационная установка СПГ']),
     ('oil-extraction',
      'Добыча нефти',
      ['Crude oil production',
       'Нефтедобыча',
       'Эксплуатация нефтяных скважин',
       'Извлечение нефти из пласта',
       'Промысловая добыча нефти',
       'Нефтедобывающее предприятие',
       'Разработка нефтяных месторождений',
       'Upstream crude extraction',
       'Добыча сырой нефти']),
     ('oil-refining',
      'Нефтепереработка',
      ['Crude oil refining',
       'Переработка нефти на НПЗ',
       'Нефтеперерабатывающий завод',
       'Ректификация нефти',
       'Получение нефтепродуктов из сырой нефти',
       'Refinery operations',
       'Установка первичной переработки нефти',
       'Промышленная нефтепереработка',
       'Oil refining complex']),
     ('fuels-trading',
      'Оптовая торговля нефтепродуктами',
      ['Wholesale petroleum product trading',
       'Оптовые поставки бензина',
       'Трейдинг дизельного топлива',
       'Реализация нефтепродуктов оптом',
       'Дистрибуция моторного топлива трейдером',
       'Закупка и перепродажа бензина крупным покупателям',
       'Оптовый сбыт ГСМ',
       'Bulk diesel trading',
       'Торговля нефтепродуктами на оптовом рынке']),
     ('power-generation',
      'Генерация электроэнергии',
      ['Electricity generation',
       'Выработка электрической энергии',
       'Электростанция производство электроэнергии',
       'Тепловая электрогенерация',
       'Производство электричества на ГРЭС',
       'Power plant electricity production',
       'Генерирующая компания выработка мощности',
       'Электрическая генерация',
       'Эксплуатация генерирующих энергоблоков']),
     ('power-transmission',
      'Передача электроэнергии по сетям',
      ['Electricity transmission grid',
       'Магистральная передача электроэнергии',
       'Транспортировка электрической энергии по ЛЭП',
       'Эксплуатация высоковольтных линий электропередачи',
       'Услуги передачи электрической энергии',
       'Сетевая организация магистральные ЛЭП',
       'High-voltage power transmission',
       'Электросетевой транзит мощности',
       'Управление магистральной электрической сетью']),
     ('power-retail',
      'Сбыт электроэнергии потребителям',
      ['Retail electricity supply',
       'Гарантирующий поставщик электроэнергии',
       'Продажа электроэнергии конечным потребителям',
       'Энергосбытовая организация',
       'Электроснабжение конечного покупателя',
       'Розничный рынок электрической энергии сбыт',
       'Electricity retailer',
       'Энергосбыт договор с потребителем',
       'Коммерческий сбыт электрической энергии'])]
    assert len(domains) == 13 and all(len(v) == 9 for _, _, v in domains)
    right = [rec(f'IND:{id}', activity=name) for id, name, _ in domains]
    queries = []
    for i, (id, _, variants) in enumerate(domains):
        for j, v in enumerate(variants):
            # Nine independent, industry-specific dangerous contrasts per LEFT.
            bad = [f'IND:{domains[(i + k) % len(domains)][0]}' for k in range(1, 10)]
            queries.append(query(rec(f'IND:{id}:{j}', activity=v), [f'IND:{id}'], bad))
    assert len(queries) == 117
    yield group('critical-industry-117', 'RU/EN descriptions of industrial activities',
        'RU/EN sector descriptions',
        'Match ONLY broad economic industry. Ignore city, legal entity and product identity. Do not equate industrial neighbors or operations just because they appear in the same supply chain.',
        ['activity'], ['activity'], [sem(['activity'], ['activity'], 'Same broad economic industry only')], right, queries)

    # Broad-industry membership deliberately allows multiple answers, unlike
    # the 117 operation-specific contrast cases above.
    industry_right = [rec('upstream', text='Добыча природного газа'),
                      rec('pipeline', text='Магистральный транспорт газа'),
                      rec('storage', text='Подземное хранение газа'),
                      rec('power', text='Генерация электроэнергии')]
    yield group('critical-broad-gas-industry', 'Business activity descriptions', 'Energy activity register',
        'Find all activities in the natural-gas value chain, regardless of the particular operation. Do not conflate natural gas and electric power sectors.',
        ['text'], ['text'], [sem(['text'], ['text'], 'Same broad natural-gas industry, not identical business operation')], industry_right,
        [query(rec('gas-chain', text='Natural gas upstream and gas transport industry'),
               ['upstream','pipeline','storage'],['power'])])

    right = [rec('gas-sales', activity='Продажа природного газа'), rec('gas-prod', activity='Добыча природного газа'),
             rec('oil-sales', activity='Продажа нефти'), rec('oil-prod', activity='Добыча нефти')]
    for criterion, ids, dangerous in [
        ('product', ['gas-sales', 'gas-prod'], ['oil-sales', 'oil-prod']),
        ('operation', ['gas-sales', 'oil-sales'], ['gas-prod', 'oil-prod']),
    ]:
        yield group('critical-switch-'+criterion, 'Natural-language economic operation', 'Economic activity catalog',
            f'Match ONLY {criterion}; ignore the other attribute even if similar.', ['activity'], ['activity'],
            [sem(['activity'], ['activity'], f'Same {criterion} alone')], right,
            [query(rec('gas-sale', activity='Natural gas sales'), ids, dangerous)])

    # Parent/subsidiary/department distinction. Explicit synthetic ownership facts
    # are host-side context; never infer membership from legal-name similarity.
    region_catalogs = [('region_name', 'RU and EN region names'), ('region_code', 'Canonical region code')]
    region_aliases = [alias('region_name','Омск','oms'),alias('region_name','Omsk','oms'),
                      alias('region_name','Томск','tom'),alias('region_name','Tomsk','tom'),
                      alias('region_code','55','oms'),alias('region_code','70','tom')]
    company_right = [
        rec('parent-oms', name='Polar Holdings', region='55', role='parent'),
        rec('subsidiary-oms', name='Polar Refinery', region='55', role='subsidiary'),
        rec('subsidiary-tom', name='Polar Refinery', region='70', role='subsidiary'),
        rec('unrelated-oms', name='Polar Logistics', region='55', role='subsidiary'),
    ]
    for kind, source, target, bad in [
        ('same-legal', 'Polar Refinery', 'subsidiary-oms', ['parent-oms','subsidiary-tom','unrelated-oms']),
        ('parent', 'Polar Refinery', 'parent-oms', ['subsidiary-oms','subsidiary-tom']),
        ('subsidiary', 'Polar Holdings', 'subsidiary-oms', ['parent-oms','subsidiary-tom','unrelated-oms']),
    ]:
        condition = {'same-legal':'Same juridical entity, NOT a parent, affiliate or same-name entity in another region',
                     'parent':'Find the directly owning parent of LEFT in the same region, not LEFT itself',
                     'subsidiary':'Find the direct controlled subsidiary in the same region, not the parent'}[kind]
        left = rec('ORG:'+kind, name=source, region='Омск')
        # relationship ground truth for synthetic organizational tree; matching
        # should use facts when authoritative and abstain without facts.
        yield group('critical-org-'+kind, 'Corporate entity and region', 'Corporate entities with role and region', condition,
            ['name','region'], ['name','region','role'],
            [cat('region','region','region_name','region_code'), sem(['name'], ['name'], condition,kind!='same-legal')],
            company_right,[query(left,[target],bad)],region_catalogs,region_aliases,
            [fact(1, left['id'], target)] if kind != 'same-legal' else [])

    # Full combination: company + function + region. These are distinct
    # fields rather than an unstructured name; do not leak labels as columns.
    dept_right = [rec('om-sales',company='Polar Refinery',unit='Sales department',region='55'),
                  rec('tom-sales',company='Polar Refinery',unit='Sales department',region='70'),
                  rec('om-prod',company='Polar Refinery',unit='Production department',region='55'),
                  rec('om-other',company='Polar Logistics',unit='Sales department',region='55')]
    yield group('critical-org-unit-region', 'Department, company and region', 'Corporate departments',
        'Find a department in the SAME company AND the SAME region AND with the SAME function; all three mandatory.',
        ['company','unit','region'],['company','unit','region'],
        [sem(['company'],['company'],'Same legal company'),
         sem(['unit'],['unit'],'Same department function'),
         cat('region','region','region_name','region_code')],dept_right,
        [query(rec('dept-oms',company='Polar Refinery',unit='Отдел продаж',region='Омск'), ['om-sales'], ['tom-sales','om-prod','om-other']),
         query(rec('dept-unknown',company='Polar Refinery',unit='Отдел продаж',region=None), [], [])],
        region_catalogs,region_aliases)

    # No asserted winner when the requested distinguishing fact is missing.
    yield group('critical-org-abstain', 'Corporate division with incomplete ownership', 'Candidate corporate departments',
        'Only approve exact department ownership with known entity and region; missing identity or region requires review.',
        ['unit','region'],['unit','region'],[sem(['unit'],['unit'],'Same department function'),
        cat('region','region','region_name','region_code')],
        [rec(r['id'], unit=r['fields']['unit']['value'], region=r['fields']['region']['value']) for r in dept_right],
        [query(rec('unknown-region',unit='Отдел продаж',region=None), [], []),
         query(rec('unknown-role',unit='Polar Division',region='Омск'), [], [])],region_catalogs,region_aliases)

    # Time-dependent ownership: same LEFT name, owner changed exactly on boundary.
    facts = [fact(1,'unit-1','parent-oms',None,'2024-01-01'),
             fact(1,'unit-1','subsidiary-oms','2024-01-01',None)]
    yield group('critical-org-scd2', 'Division identity and as-of date', 'Registered owners',
        'Find directly owning legal entity at LEFT date. Honor half-open validity boundaries; wrong historical owner must not be matched.',
        ['unit','region','date'], ['name','region','role'],
        [cat('region','region','region_name','region_code'), sem(['unit'],['name'],'Known direct ownership of this unit',True)],
        company_right,
        [query(rec('unit-1',unit='Polar division',region='Омск',date='2023-12-31'), ['parent-oms'], ['subsidiary-oms']),
         query(rec('unit-1',unit='Polar division',region='Омск',date='2024-01-01'), ['subsidiary-oms'], ['parent-oms']),
         query(rec('unit-no-date',unit='Polar division',region='Омск',date=None), [], [])],
        region_catalogs,region_aliases,facts,date='date')

    # Hard conflict versus high similarity across mandatory dimensions.
    yield group('critical-org-hard-conflicts', 'Company, business sector, region and unit', 'Enterprise reference',
        'All four dimensions mandatory. A conflict in one dimension cannot be outweighed by high similarity in three others.',
        ['company','industry','region','unit'],['company','industry','region','unit'],
        [sem(['company'],['company'],'Same legal entity'),sem(['industry'],['industry'],'Same industry'),
         sem(['region'],['region'],'Same region'),sem(['unit'],['unit'],'Same function')],
        [rec('correct',company='Polaris',industry='Газодобыча',region='Омск',unit='Отдел сбыта'),
         rec('wrong-region',company='Polaris',industry='Газодобыча',region='Томск',unit='Отдел сбыта'),
         rec('wrong-industry',company='Polaris',industry='Розничная торговля',region='Омск',unit='Отдел сбыта'),
         rec('wrong-unit',company='Polaris',industry='Газодобыча',region='Омск',unit='Производственный отдел'),
         rec('wrong-company',company='Polaris Logistics',industry='Газодобыча',region='Омск',unit='Отдел сбыта')],
        [query(rec('quad',company='Polaris',industry='Добыча природного газа',region='Омск',unit='Sales department'),
               ['correct'],['wrong-region','wrong-industry','wrong-unit','wrong-company'])])

    # Russian-only hard negative: two similar Gazprom names, same Tomsk
    # marker, different legal entities and fundamentally different operations.
    # No ownership facts asserted without a source and as-of date.
    tomsk_right = [
        rec('transport-tomsk', name='ООО «Газпром трансгаз Томск»', activity='Магистральный транспорт газа', region='Томск'),
        rec('production-tomsk', name='ООО «Газпром добыча Томск»', activity='Добыча природного газа', region='Томск'),
        rec('transport-omsk', name='Газотранспортное предприятие Омск', activity='Магистральный транспорт газа', region='Омск'),
    ]
    yield group('critical-ru-tomsk-legal', 'Наименования российских юридических лиц',
        'Справочник организаций нефтегазовой отрасли',
        'Найти то же юридическое лицо, а не организацию группы в том же городе. Сходство названия не доказывает идентичность.',
        ['name'], ['name','activity','region'], [sem(['name'],['name'],'То же юридическое лицо')], tomsk_right,
        [query(rec('transgaz',name='Газпром трансгаз Томск'),['transport-tomsk'],['production-tomsk']),
         query(rec('production',name='Газпром добыча Томск'),['production-tomsk'],['transport-tomsk']),
         query(rec('ambiguous',name='ООО ГТТ'),[],[])])
    yield group('critical-ru-tomsk-operation', 'Наименования и деятельность организаций РФ',
        'Справочник операций компаний газового сектора',
        'Найти оператора магистральной транспортировки газа именно в Томске. Добыча газа и иной регион должны исключаться.',
        ['name','activity','region'], ['name','activity','region'],
        [sem(['activity'],['activity'],'Только магистральная транспортировка газа'),
         sem(['region'],['region'],'Только та же территория деятельности')], tomsk_right,
        [query(rec('tomsk-transport',name='Газпром, Томск',activity='Транспортировка газа по магистральным газопроводам',region='Томск'),
               ['transport-tomsk'],['production-tomsk','transport-omsk'])])
    ru_operations = [rec('extraction',text='Добыча природного газа'),
        rec('transport',text='Магистральная транспортировка природного газа'),
        rec('distribution',text='Распределение газа по местным сетям'),
        rec('storage',text='Подземное хранение газа'),
        rec('processing',text='Переработка природного газа'),
        rec('preparation',text='Подготовка природного газа к транспорту')]
    yield group('critical-ru-gas-operation', 'Русские формулировки хозяйственных операций в газовой отрасли',
        'Русскоязычный отраслевой справочник',
        'Сопоставить именно хозяйственную операцию, не только газовую отрасль. Магистральный транспорт, газораспределение, добыча, хранение и переработка различны.',
        ['text'], ['text'], [sem(['text'],['text'],'Та же хозяйственная операция')], ru_operations,
        [query(rec('q-extraction',text='Извлечение газа из недр'),['extraction'],['transport','processing']),
         query(rec('q-mainline',text='Перекачка газа по магистральному трубопроводу'),['transport'],['distribution','extraction']),
         query(rec('q-storage',text='Закачка природного газа в ПХГ'),['storage'],['transport']),
         query(rec('q-preparation',text='Подготовка газового сырья'),[],[])])
    instruments = [rec('ttf-outright', label='ICE Dutch TTF Natural Gas Futures Jan 2027'),
                   rec('ttf-basis', label='TTF versus Henry Hub basis spread Jan 2027'),
                   rec('ttf-option', label='ICE Dutch TTF Gas Option Jan 2027'),
                   rec('ttf-feb', label='ICE Dutch TTF Natural Gas Futures Feb 2027'),
                   rec('hh-outright', label='Henry Hub Natural Gas Futures Jan 2027'),
                   rec('brent', label='ICE Brent Crude Futures Jan 2027'),
                   rec('wti', label='NYMEX WTI Crude Futures Jan 2027')]
    yield group('critical-trading-instruments', 'Commodity trading contracts', 'Exchange energy instrument catalog',
        'Match the same underlying benchmark, outright/basis/option instrument type and delivery period. Do not treat a basis spread, an option or adjacent month as the outright future.',
        ['label'], ['label'], [sem(['label'],['label'],'Same benchmark, instrument type and delivery month')], instruments,
        [query(rec('ttf',label='TTF January 2027 outright gas future'),['ttf-outright'],['ttf-basis','ttf-option','ttf-feb','hh-outright']),
         query(rec('hh',label='Henry Hub January 2027 natural gas futures'),['hh-outright'],['ttf-outright','ttf-basis']),
         query(rec('brent',label='Brent January 2027 crude oil future'),['brent'],['wti'])])

    # Scale must exercise difficult competitors inside Top-K, not simply fill the
    # universe with random unique strings. Rust will add filler to 100k.
    yield group('critical-org-scale-100k', 'Company names with mandatory region', 'Reference companies',
        'Same legal entity AND same region; do not conflate near-identical names across regions.',
        ['name','region'],['name','region'],
        [sem(['name'],['name'],'Same legal entity'),sem(['region'],['region'],'Same region')],
        [rec('target',name='Polar Refinery',region='Omsk'),
         rec('near1',name='Polar Refinery',region='Tomsk'),
         rec('near2',name='Polar Refinery Holdings',region='Omsk'),
         rec('near3',name='Polar Refinery Logistics',region='Omsk')],
        [query(rec('scale-1',name='Polar Refinery',region='Omsk'), ['target'], ['near1','near2','near3'])],scale=100000)


if __name__ == '__main__':
    panels_ = list(panels())
    print(f'{len(panels_)} panels, {sum(len(g["queries"]) for g in panels_)} LEFT queries')
