import json


def main(path):
    heads = [
        "backbone_group0",
        "backbone_group1",
        "backbone_group2",
        "backbone_group3",
        "neck_group0",
        "neck_group1",
        "neck_group2",
        "neck_group3",
        "view_transformation",
        "temporal",
        "bev_upsample",
        "bev_encoder",
        "obstacle_head",
        "map_head",
        "freespace_head",
        "planning_head",
        "logic_head",
    ]
    # type_list = ["/Softmax", "/Mul", "/Conv", "/MatMul", "/Gather", "/Add", "_transpose_", "_reshape_","/Resize"]

    filename = path
    with open(filename, 'r', encoding='utf-8') as file:
        data = json.load(file)
        print("=" * 30, "模型信息", "=" * 30)
        print("计算量:", round(data["summary"]["BPU OPs per run (effective)"] / 10 ** 9, 2), "Gops")
        print("延时:", round(1000 / data["summary"]["FPS"], 2), "ms")
        print("HBDK版本号:", data["summary"]["HBDK version"])
        print("编译选项：", data["summary"]["compiling options"])

        type_dict = {}
        ops_dic = {}
        compute_dic = {}
        io_dict = {}
        top10_dict = {}
        com_top10_dict = {}
        io_top10_dict = {}
        total_ops = 0
        total_compute = 0
        total_io = 0
        for i, op in enumerate(data["summary"]["layer details"]):
            if i:
                parts = op[0].split('/')
                ops = op[1] if isinstance(op[1], int) else 0
                com_cost = 0 if op[2] == "<1 us" or op[2].isdigit() else int(op[2].split(' ', 1)[0])
                io_cost = 0 if op[3] == "<1 us" or op[3].isdigit() else int(op[3].split(' ', 1)[0]) + 0 if op[
                                                                                                               4] == "<1 us" or \
                                                                                                           op[
                                                                                                               4].isdigit() else int(
                    op[4].split(' ', 1)[0])
                total_ops += ops
                total_compute += com_cost
                total_io += io_cost
                # import pdb; pdb.seta0b360a3-7a04-4e94-b3c4-6b53dfd82f50_trace()
                cost = com_cost + io_cost
                if len(parts) > 2:
                    if parts[1] not in ops_dic:
                        ops_dic[parts[1]] = ops
                        compute_dic[parts[1]] = com_cost
                        io_dict[parts[1]] = io_cost
                    else:
                        ops_dic[parts[1]] += ops
                        compute_dic[parts[1]] += com_cost
                        io_dict[parts[1]] += io_cost
                    total_ops += ops
                    total_compute += com_cost
                    total_io += io_cost
                # for type in type_list:
                #     if type in op[0]:
                #         if type not in type_dict:
                #             type_dict[type] = cost
                #         else:
                #             type_dict[type] += cost

                for head in heads:
                    if head in op[0]:
                        if "Mod" in op[0]:
                            head_name = op[0].split('"Mod": ')[1].split('  "Id": ')[0].split('.')[1].split('"')[0]
                        else:
                            head_name = op[0]
                        if head_name not in ops_dic:
                            ops_dic[head_name] = ops
                            compute_dic[head_name] = com_cost
                            io_dict[head_name] = io_cost
                        else:
                            ops_dic[head_name] += ops
                            compute_dic[head_name] += com_cost
                            io_dict[head_name] += io_cost
                    total_ops += ops
                    total_compute += com_cost
                    total_io += io_cost

                if len(top10_dict) > 9:
                    min_key, min_value = min(top10_dict.items(), key=lambda item: item[1])
                    if cost > min_value:
                        top10_dict[op[0]] = cost
                        del top10_dict[min_key]
                else:
                    top10_dict[op[0]] = cost

                if len(com_top10_dict) > 9:
                    min_key, min_value = min(com_top10_dict.items(), key=lambda item: item[1])
                    if cost > min_value:
                        com_top10_dict[op[0]] = cost
                        del com_top10_dict[min_key]
                else:
                    com_top10_dict[op[0]] = cost

                if len(io_top10_dict) > 9:
                    min_key, min_value = min(io_top10_dict.items(), key=lambda item: item[1])
                    if cost > min_value:
                        io_top10_dict[op[0]] = cost
                        del io_top10_dict[min_key]
                else:
                    io_top10_dict[op[0]] = cost

        print("=" * 30, "各模块计算量", "=" * 30)
        for key, value in ops_dic.items():
            if key == "bev2.0_bev_multitask_temporal_driving":
                continue
            print(key, ": ", round(value / 10 ** 10, 2), "Gops", " ", round(value / ops_dic['home'] * 100, 2), "%")

        print("=" * 30, "各模块计算耗时", "=" * 30)
        for key, value in compute_dic.items():
            if key == "bev2.0_bev_multitask_temporal_driving":
                continue
            print(key, ": ", round(value / 1000, 2), "ms", " ", round(value / compute_dic['home'] * 100, 2), "%")

        print("=" * 30, "各模块io耗时", "=" * 30)
        for key, value in io_dict.items():
            if key == "bev2.0_bev_multitask_temporal_driving":
                continue
            print(key, ": ", round(value / 1000, 2), "ms", " ", round(value / io_dict['home'] * 100, 2), "%")


if __name__ == '__main__':
    main(
        path="compile_outputs_v8_driving_release_debug/perf/bev2.0_bev_multitask_temporal_driving.json"
    )
