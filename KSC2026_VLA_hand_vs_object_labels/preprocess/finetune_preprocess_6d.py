import argparse
import json

import pandas as pd


def assign_bin(data_point, bins):
    for i in range(len(bins) - 1):
        if bins[i] <= data_point < bins[i + 1]:
            return i
    if data_point >= bins[len(bins) - 1]:
        return len(bins) - 2
    if data_point <= bins[0]:
        return 0
    return None


def main(args):
    with open(args.input_path, 'r') as infile:
        input_jsonl = json.load(infile)

    dims = {len(inst['conversations'][1]['raw_actions']) for inst in input_jsonl}
    assert len(dims) == 1 and dims <= {6, 7}, f"행동 칸 수가 섞여 있거나 6/7이 아님: {dims}"
    n_dim = dims.pop()
    has_gripper = n_dim == 7
    print(f"행동 칸 수: {n_dim} (그리퍼 {'있음' if has_gripper else '없음'}), 샘플 {len(input_jsonl)}개")

    # 연속값 6칸(위치 3 + 회전 3)만 구간으로 나눈다.
    cont = [[float(inst['conversations'][1]['raw_actions'][j]) for inst in input_jsonl] for j in range(6)]
    total_bin = []
    for j, values in enumerate(cont):
        _, bins = pd.qcut(pd.Series(values), args.discretize_bins, labels=False,
                          retbins=True, duplicates='drop')
        total_bin.append(bins)
        print(f"bin {j}: {len(bins) - 1}개 구간, 범위 {bins[0]:.4f} ~ {bins[-1]:.4f}")

    output = []
    for inst in input_jsonl:
        action = [float(v) for v in inst['conversations'][1]['raw_actions']]
        tokens = [assign_bin(action[j], total_bin[j]) for j in range(6)]
        if has_gripper:
            tokens.append(int(action[6]))
        instruction = inst['conversations'][0]['value'].replace('<image>\n', "")
        output.append({
            'id': inst['id'],
            'image': inst['image'],
            'raw_actions': action,
            'action': tokens,
            'fields': '[instruction],[vision],action',
            'instruction': f"<s> You are a helpful assistant. USER: {instruction} ASSISTANT:",
        })

    if has_gripper:
        total_bin.append([-0.5, 0.5, 1.5])

    with open(args.output_filename, 'w') as outfile:
        for row in output:
            outfile.write(json.dumps(row) + '\n')
    pd.DataFrame(total_bin).to_csv(args.csv_filename, index=False)
    print(f"저장: {args.output_filename}, {args.csv_filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LAPA 파인튜닝 데이터 전처리 (6칸/7칸)")
    parser.add_argument('--input_path', type=str, required=True)
    parser.add_argument('--output_filename', type=str, required=True)
    parser.add_argument('--csv_filename', type=str, required=True)
    parser.add_argument('--discretize_bins', type=int, default=244)
    main(parser.parse_args())
