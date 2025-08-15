import json

if __name__ == "__main__":
    json_path = "bev_lite_v8_0_0_driving_exp7_qat_20250224_102608/models/pr_training_qat_step_7808/pr_map.json"

    json_dict = json.load(open(json_path, "r"))

    res_dict = {}

    for category, conf_pr_list in json_dict.items():
        nearest_value = float("inf")
        nearest_conf = 0
        for value in conf_pr_list[:-10]:
            conf, p, r = value
            if abs(p - r) < nearest_value:
                nearest_value = abs(p - r)
                nearest_conf = conf
        res_dict[category] = [nearest_conf, nearest_value]

    for category, value in res_dict.items():
        print(category, value)
