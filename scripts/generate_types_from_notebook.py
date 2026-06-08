import argparse
from itertools import chain, combinations
from pathlib import Path
import shutil

import numpy as np
from prefixspan import PrefixSpan
from tqdm import tqdm


def powerset(iterable, num):
    s = list(iterable)
    return list(chain.from_iterable(combinations(s, r) for r in range(1, num)))


def read_id_file(path):
    raw_to_id = {}
    raw_id_to_value = {}
    with path.open() as file:
        for row in file.readlines():
            value, idx = row.strip().split('\t')[:2]
            raw_to_id[value] = int(idx)
            raw_id_to_value[int(idx)] = value
    return raw_to_id, raw_id_to_value


def main():
    parser = argparse.ArgumentParser(description='Generate ANoT type files by following data_process_and_analysis.ipynb.')
    parser.add_argument('--dataset', required=True, help='Dataset directory name, e.g. ICEWS14s or YAGO.')
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--k', type=int, default=5, help='Maximum number of types kept for each entity. Notebook default is 5.')
    parser.add_argument('--topk', type=int, default=1000, help='PrefixSpan top-k value. Notebook default is 1000.')
    parser.add_argument('--initial-pattern-len', type=int, default=3, help='Notebook default patt_len is 3.')
    parser.add_argument('--max-match-per-entity', type=int, default=5, help='Notebook default match_num cutoff is 5.')
    parser.add_argument('--overlap-threshold', type=float, default=0.8, help='Notebook default cover_ratio threshold is 0.8.')
    parser.add_argument('--max-cover-merge-passes', type=int, default=5, help='Notebook default maximum merge passes is 5.')
    parser.add_argument('--verbose-dicts', action='store_true', help='Print large dictionaries, matching notebook debugging cells.')
    args = parser.parse_args()

    dataset_dir = Path(args.data_root) / args.dataset
    dataset_name_for_branch = args.dataset + '/'
    if not dataset_dir.exists():
        raise FileNotFoundError(dataset_dir)

    raw_e2id_dict, raw_id2e_dict = read_id_file(dataset_dir / 'entity2id.txt')
    print(len(raw_e2id_dict))
    if 0 in raw_id2e_dict:
        print(raw_id2e_dict[0])
    e_num = len(raw_e2id_dict)
    print('e_num:', e_num)

    raw_r2id_dict, raw_id2r_dict = read_id_file(dataset_dir / 'relation2id.txt')
    print(len(raw_r2id_dict))
    if 0 in raw_id2r_dict:
        print(raw_id2r_dict[0])
    r_num = len(raw_r2id_dict)
    print(r_num)

    triple_2_t = {}
    with (dataset_dir / 'train.txt').open() as file:
        for fact in file.readlines():
            s, r, o, t = fact.strip().split('\t')[:4]
            s = int(s)
            r = int(r)
            o = int(o)
            if (s, r, o) not in triple_2_t.keys():
                triple_2_t[(s, r, o)] = []
            triple_2_t[(s, r, o)].append(t)
            if (o, r, s) not in triple_2_t.keys():
                triple_2_t[(o, r, s)] = []
            triple_2_t[(o, r, s)].append(t)

    print(len(triple_2_t))
    repeat_num = 0
    for key in triple_2_t.keys():
        if len(triple_2_t[key]) > 1:
            repeat_num += 1
    print(repeat_num)

    seen_e_set = set()
    seen_r_set = set()
    raw_e2rset_dict = {}
    raw_r_type_set = set()
    raw_r_type_list = []
    raw_e_2_type_list = []
    with (dataset_dir / 'train.txt').open() as file:
        for fact in file.readlines():
            s, r, o, t = fact.strip().split('\t')[:4]
            s = int(s)
            r = int(r)
            o = int(o)
            int(t)

            if s not in raw_e2rset_dict.keys():
                raw_e2rset_dict[s] = set()
            if o not in raw_e2rset_dict.keys():
                raw_e2rset_dict[o] = set()
            raw_e2rset_dict[s].add(r)
            raw_e2rset_dict[o].add(r + r_num)

            seen_e_set.add(s)
            seen_e_set.add(o)
            seen_r_set.add(r)
            seen_r_set.add(r + r_num)

    for key in raw_e2rset_dict.keys():
        raw_e2rset_dict[key] = sorted(raw_e2rset_dict[key])
        raw_r_type_set.add(tuple(raw_e2rset_dict[key]))
        raw_r_type_list.append(tuple(raw_e2rset_dict[key]))
        raw_e_2_type_list.append(key)

    print(len(seen_e_set))
    print(len(seen_r_set))
    print(len(raw_r_type_set))
    if args.verbose_dicts:
        print(raw_e2rset_dict)
        print(raw_r_type_set)
        print(seen_e_set)

    cover_e_set = set()
    cover_r_set = set()
    e_list = raw_e_2_type_list
    sequence_list = raw_r_type_list.copy()
    match_num = [0] * len(sequence_list)
    tmp_freq_rset = []
    raw_data = []
    freq_rset = set()

    fail_num = 0
    patt_len = args.initial_pattern_len

    def cover_e(patt, matches):
        cover_entities = set()
        for i in matches:
            if match_num[i[0]] < args.max_match_per_entity:
                cover_entities.add(e_list[i[0]])
                match_num[i[0]] += 1
            else:
                cover_entities.add(e_list[i[0]])
                sequence_list[i[0]] = tuple([])
                match_num[i[0]] += 1

        tmp_freq_rset.append((len(cover_entities), tuple(sorted(patt)), tuple(sorted(cover_entities))))

    while len(cover_e_set & seen_e_set) != len(seen_e_set):
        tmp_freq_rset = []
        pre_num_cover_e = len(cover_e_set)

        ps = PrefixSpan(sequence_list)
        ps.topk(
            args.topk,
            closed=True,
            filter=lambda patt, matches: len(patt) > patt_len and tuple(sorted(patt)) not in freq_rset,
            callback=cover_e,
        )

        tmp_num_cover_e = pre_num_cover_e
        for rset in tmp_freq_rset:
            if rset[1] not in freq_rset:
                cover_r_set = cover_r_set | set(rset[1])
                cover_e_set = cover_e_set | set(rset[2])
                if len(cover_e_set) > tmp_num_cover_e:
                    print([len(cover_e_set), len(cover_r_set)])
                    tmp_num_cover_e = len(cover_e_set)
                    raw_data.append(rset)
                    freq_rset.add(rset[1])

        if pre_num_cover_e == len(cover_e_set):
            fail_num += 1
        else:
            pre_num_cover_e = len(cover_e_set)
        if fail_num == 3:
            fail_num = 0
            patt_len = patt_len - 1

    print(len(freq_rset))

    sorted_freq_r_list = sorted(raw_data, key=lambda x: len(x[1]), reverse=True)

    sparse_type_set = set()
    childset_2_fatherset = {}
    cover_e_2_freq_r_dict = {}
    filtered_freq_r_2_cover_e_dict = {}
    for sub_r_set in tqdm(sorted_freq_r_list):
        patt = tuple(sorted(sub_r_set[1]))
        cover_e_value = sub_r_set[2]
        if 'YAGO' in dataset_name_for_branch:
            filtered_freq_r_2_cover_e_dict[patt] = tuple(sorted(cover_e_value))
            continue

        if patt in childset_2_fatherset.keys():
            fathersets = childset_2_fatherset[patt]
            for father_set in fathersets:
                filtered_freq_r_2_cover_e_dict[father_set] = tuple(
                    sorted(set(filtered_freq_r_2_cover_e_dict[father_set]) | set(cover_e_value))
                )

        else:
            if len(cover_e_value) >= 5:
                filtered_freq_r_2_cover_e_dict[patt] = tuple(sorted(cover_e_value))
                childsets = powerset(patt, len(patt) + 1)
                for child_set in childsets:
                    child_set = tuple(sorted(child_set))
                    if child_set not in childset_2_fatherset.keys():
                        childset_2_fatherset[child_set] = []
                    childset_2_fatherset[child_set].append(patt)
            else:
                childsets = powerset(patt, len(patt))
                flag = 0
                for child_set in childsets:
                    child_set = tuple(sorted(child_set))
                    if child_set in childset_2_fatherset.keys():
                        flag = 1
                        fathersets = childset_2_fatherset[child_set]
                        for father_set in fathersets:
                            filtered_freq_r_2_cover_e_dict[father_set] = tuple(
                                sorted(set(filtered_freq_r_2_cover_e_dict[father_set]) | set(cover_e_value))
                            )
                if flag == 0:
                    filtered_freq_r_2_cover_e_dict[patt] = tuple(sorted(cover_e_value))
                    if len(cover_e_value) == 1:
                        sparse_type_set.add(patt)

    print('Number of sparse types: ' + str(len(sparse_type_set)))
    print('Sparse types: ' + str(sparse_type_set))

    for key in filtered_freq_r_2_cover_e_dict.keys():
        value = tuple(sorted(filtered_freq_r_2_cover_e_dict[key]))
        if value not in cover_e_2_freq_r_dict.keys():
            cover_e_2_freq_r_dict[value] = tuple(sorted(key))
        else:
            cover_e_2_freq_r_dict[value] = tuple(sorted(set(cover_e_2_freq_r_dict[value]) | set(key)))

    print('Number of types: ' + str(len(cover_e_2_freq_r_dict.keys())))

    if 'YAGO' not in dataset_name_for_branch:
        cover_e_set = set()
        for key in cover_e_2_freq_r_dict.keys():
            cover_e_set = cover_e_set | set(key)
        print(len(cover_e_set & seen_e_set))

        del_num = 1
        times = 0
        while del_num != 0 and times < args.max_cover_merge_passes:
            times += 1
            sorted_cover_e_list = sorted(cover_e_2_freq_r_dict.items(), key=lambda x: len(x[0]), reverse=False)

            del_set = set()
            add_dict = {}
            for i in tqdm(range(len(sorted_cover_e_list) - 1)):
                cover_e_value = sorted_cover_e_list[i][0]
                patt = sorted_cover_e_list[i][1]
                in_i = i + 1
                while in_i < len(sorted_cover_e_list):
                    in_cover_e = sorted_cover_e_list[in_i][0]
                    in_patt = sorted_cover_e_list[in_i][1]
                    in_i += 1

                    cover_ratio = float(len(set(cover_e_value) & set(in_cover_e))) / float(
                        min(len(cover_e_value), len(in_cover_e))
                    )
                    if cover_ratio >= args.overlap_threshold:
                        if in_cover_e not in add_dict.keys():
                            add_dict[in_cover_e] = []
                        add_dict[in_cover_e].append([set(cover_e_value), set(patt)])
                        del_set.add(cover_e_value)
                    else:
                        if len(cover_e_value) < 5 and len(set(cover_e_value) - set(in_cover_e)) < len(cover_e_value):
                            if in_cover_e not in add_dict.keys():
                                add_dict[in_cover_e] = []
                            add_dict[in_cover_e].append([set(cover_e_value), set(patt)])
                            del_set.add(cover_e_value)

            del_num = 0
            cover_e_2_freq_r_dict = {}
            for item in sorted_cover_e_list:
                cover_e_value = item[0]
                patt = item[1]

                if cover_e_value in add_dict.keys():
                    new_cover_e = set(cover_e_value)
                    new_patt = set(patt)
                    for in_item in add_dict[cover_e_value]:
                        new_cover_e = new_cover_e | in_item[0]
                        new_patt = new_patt | in_item[1]
                    new_cover_e = tuple(sorted(new_cover_e))
                    new_patt = tuple(sorted(new_patt))
                    cover_e_2_freq_r_dict[new_cover_e] = new_patt
                else:
                    if cover_e_value in del_set:
                        del_num += 1
                        continue
                    else:
                        cover_e_2_freq_r_dict[tuple(cover_e_value)] = tuple(patt)

            print('DEL ' + str(del_num) + ' types')
            cover_e_set = set()
            for key in cover_e_2_freq_r_dict.keys():
                cover_e_set = cover_e_set | set(key)
            print([len(cover_e_set & seen_e_set), len(cover_e_set), len(seen_e_set)])

        filtered_freq_r_2_cover_e_dict = {}
        for cover_e_value in cover_e_2_freq_r_dict.keys():
            patt = cover_e_2_freq_r_dict[cover_e_value]
            if patt not in filtered_freq_r_2_cover_e_dict.keys():
                filtered_freq_r_2_cover_e_dict[patt] = cover_e_value
            else:
                filtered_freq_r_2_cover_e_dict[patt] = tuple(
                    sorted(set(cover_e_value) | set(filtered_freq_r_2_cover_e_dict[patt]))
                )

    print('Number of filtered types: ' + str(len(filtered_freq_r_2_cover_e_dict.keys())))

    if args.verbose_dicts:
        print(filtered_freq_r_2_cover_e_dict)

    cover_e_set = set()
    for value in filtered_freq_r_2_cover_e_dict.values():
        cover_e_set = cover_e_set | set(value)
    print(len(cover_e_set & seen_e_set))

    uncover_e_set = seen_e_set.copy()
    final_r_types = set()
    iter_num = 1

    while len(uncover_e_set) > 0:
        print('iter' + str(iter_num) + '|' + str(len(final_r_types)) + '|' + str(len(uncover_e_set)))
        iter_num += 1
        max_cover_num = 0
        max_cover_type = None
        max_cover_e = set()
        for r_type in filtered_freq_r_2_cover_e_dict.keys():
            inject_num = len(uncover_e_set & set(filtered_freq_r_2_cover_e_dict[r_type]))
            if inject_num > max_cover_num:
                max_cover_num = inject_num
                max_cover_type = r_type
                max_cover_e = set(filtered_freq_r_2_cover_e_dict[r_type])
        if max_cover_num != 0:
            uncover_e_set = uncover_e_set - max_cover_e
            final_r_types.add(max_cover_type)

    print('Final number of types: ' + str(len(final_r_types)))

    k = args.k
    e_2_type_dict = {}
    type_2_e_dict = {}

    for key in filtered_freq_r_2_cover_e_dict.keys():
        for e in filtered_freq_r_2_cover_e_dict[key]:
            if e not in e_2_type_dict.keys():
                e_2_type_dict[e] = set()
            e_2_type_dict[e].add(key)

    for e in e_2_type_dict.keys():
        old_types = e_2_type_dict[e]
        sorted_old_types = sorted(old_types, key=lambda type_value: len(filtered_freq_r_2_cover_e_dict[type_value]), reverse=True)
        new_types = sorted_old_types[:k]
        e_2_type_dict[e] = new_types
        for type_value in new_types:
            if type_value not in type_2_e_dict.keys():
                type_2_e_dict[type_value] = set()
            type_2_e_dict[type_value].add(e)

    r_2_cover_e_num = []
    e_2_type_num = []
    for key in type_2_e_dict.keys():
        r_2_cover_e_num.append(len(type_2_e_dict[key]))
    for key in e_2_type_dict.keys():
        e_2_type_num.append(len(e_2_type_dict[key]))

    print(len(type_2_e_dict.keys()))
    print([min(r_2_cover_e_num), np.mean(r_2_cover_e_num), max(r_2_cover_e_num)])
    print([min(e_2_type_num), np.mean(e_2_type_num), max(e_2_type_num)])

    if args.verbose_dicts:
        print(type_2_e_dict)

    type_2_id = {}
    type_id = 0
    with (dataset_dir / 'types.txt').open('w', encoding='utf-8') as f:
        for type_value in type_2_e_dict.keys():
            type_2_id[type_value] = type_id
            f.writelines(str(type_value) + '\t' + str(type_id) + '\n')
            type_id += 1

    e_2_type_id = {}
    with (dataset_dir / 'e2types.txt').open('w', encoding='utf-8') as f:
        for e in e_2_type_dict.keys():
            types = e_2_type_dict[e]
            ids = [type_2_id[type_value] for type_value in types]
            e_2_type_id[e] = ids
            f.writelines(str(e) + '\t' + str(ids) + '\n')

    shutil.copyfile(dataset_dir / 'types.txt', dataset_dir / 'types_bad.txt')
    shutil.copyfile(dataset_dir / 'e2types.txt', dataset_dir / 'e2types_bad.txt')

    print(len(type_2_id.items()))
    print('wrote:', dataset_dir / 'types.txt')
    print('wrote:', dataset_dir / 'e2types.txt')
    print('wrote:', dataset_dir / 'types_bad.txt')
    print('wrote:', dataset_dir / 'e2types_bad.txt')


if __name__ == '__main__':
    main()
