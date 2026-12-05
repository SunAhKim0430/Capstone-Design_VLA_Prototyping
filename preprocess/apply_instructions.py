
import argparse, csv, json, os, re, shutil

p = argparse.ArgumentParser()
p.add_argument('--csv', required=True)
p.add_argument('files', nargs='+')
a = p.parse_args()

with open(a.csv, encoding='utf-8-sig') as f:
    inst = {r['clip'].strip(): r['instruction'].strip() for r in csv.DictReader(f)}
assert all(inst.values()), "빈 지시문이 있음"
assert not any('`' in v for v in inst.values()), "지시문에 백틱(`)을 넣으면 안 됨"

for fn in a.files:
    data = json.load(open(fn))
    clips = {d['id'].split('/')[2] for d in data}
    missing = sorted(clips - inst.keys())
    assert not missing, f"{fn}: CSV에 없는 클립 {missing}"
    bak = fn.replace('.json', '.bak.json')
    if not os.path.exists(bak):
        shutil.copy(fn, bak)
    for d in data:
        c = d['id'].split('/')[2]
        conv = d['conversations'][0]
        conv['value'], n = re.subn(r'`[^`]*`', f'`{inst[c]}`', conv['value'], count=1)
        assert n == 1, f"{d['id']}: 백틱 문장을 못 찾음"
    json.dump(data, open(fn, 'w'), ensure_ascii=False)
    print(f"{fn}: {len(data)}줄, 클립 {len(clips)}개 지시문 교체 (백업 {bak})")