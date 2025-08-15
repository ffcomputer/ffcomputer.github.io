from aidisdk import AIDIClient
from aidisdk.storage.bucket_filesystem import BucketPath
import re
import os
import fnmatch


def parse_evalset_config(evalset_config: dict) -> dict:
    update_evalset_config = dict()
    for task_name, task_evalsets in evalset_config.items():
        update_evalset_config[task_name] = {
            'pack_list': [],
            'jira_key_list': []
        }
        for evalset in task_evalsets:
            if evalset['type'] == 'pack_list':
                parsed_pack_info = PackListParser.parse(evalset['dirs'])
            elif evalset['type'] == 'aidi_dataset':
                pack_list_parser = PackListParser(evalset['dataset_id'])
                parsed_pack_info = pack_list_parser.parse_aidi_dataset_id()
            else:
                evalset_type = evalset['type']
                raise NotImplementedError(f"Evalset for type {evalset_type} is not supported...")
            update_evalset_config[task_name]['pack_list'].extend(parsed_pack_info['pack_list'])
            update_evalset_config[task_name]['jira_key_list'].extend(parsed_pack_info['jira_key_list'])
    return update_evalset_config


class PackListParser:
    def __init__(self, aidi_dataset_id=None) -> None:
        self.aidi_datsaet_id = aidi_dataset_id
        if aidi_dataset_id is not None:
            self.client = AIDIClient()
        else:
            self.client = None

    @staticmethod
    def parse(pack_list):
        def find_pack_files_fix_multi(directory, date=None):
            # 一次返回多个日期
            filenames = os.listdir(directory)
            if date:
                adas_filenames = fnmatch.filter(filenames, date)
            else:
                adas_filenames = fnmatch.filter(filenames, 'ADAS*')
            if len(adas_filenames) == 0:
                return None
            adas_filenames = sorted(adas_filenames)
            target_filenames = []
            target_keys = set()
            for adas_filename in adas_filenames:
                key = '_'.join(adas_filename.split('.')[0].split('_')[:-1])
                if key not in target_keys:
                    target_keys.add(key)
                    target_filenames.append(adas_filename)
            return target_filenames
        def find_pack_files_fix(directory, date=None):
            # 提供 date 就返回匹配的 pack name
            # 没有提供就排序之后返回第一个，确保每次调用一致
            filenames = os.listdir(directory)
            if date:
                adas_filenames = fnmatch.filter(filenames, date)
            else:
                adas_filenames = fnmatch.filter(filenames, 'ADAS*')
            if len(adas_filenames) == 0:
                return None
            adas_filenames = sorted(adas_filenames)
            return adas_filenames[0]

        def find_pack_files(directory):
            # 该方法每次返回的不一定一样
            filename = None
            for root, dirs, files in os.walk(directory):
                for filename in fnmatch.filter(files, 'ADAS*'):
                    print(f"filename:{filename}")
                    break
            return filename

        index = '$Index'
        updated_pack_list = []
        for pack in pack_list:
            # filename = find_pack_files(pack)
            # filename = find_pack_files_fix(pack)
            filenames = find_pack_files_fix_multi(pack)
            if isinstance(filenames, list):
                for filename in filenames:
                    filename_parts = filename.split('_')
                    major_name = '_'.join(filename_parts[:-1])
                    matched_files = pack + '/' + major_name + f'_{index}.pack'
                    updated_pack_list.append(matched_files)
            else:
                filename_parts = filenames.split('_')
                major_name = '_'.join(filename_parts[:-1])
                matched_files = pack + '/' + major_name + f'_{index}.pack'
                updated_pack_list.append(matched_files)

        ret = dict(
            pack_list=updated_pack_list,
            jira_key_list=[None] * len(updated_pack_list)
        )
        return ret

    def parse_aidi_dataset_id(self):
        pack_info = {
            'pack_list': [],
            'jira_key_list': []
        }
        dataset_detail = self.client.dataset_v2.detail(uid=116125)
        struct_detail = self.client.struct.detail(
            item_type_name="Clip",
            struct_type_name="Clip_Jira_Info",
            item_ids=dataset_detail.item_ids,
        )
        for struct in struct_detail:
            pack_list = struct['item']['url_list']
            pack_list = self.filter_pack_list(pack_list)
            if len(pack_list) != 1:
                raise RuntimeError(f'Error in parsing pack path from AIDI dataset, get {pack_list}')
            pack_list = [BucketPath(i).to_local_path() for i in pack_list]
            pack_list = self.parse(pack_list)['pack_list']
            jira_key = struct['struct']['jira_key']
            pack_info['pack_list'].extend(pack_list)
            pack_info['jira_key_list'].append(jira_key)
        return pack_info

    def filter_pack_list(self, pack_list):
        pattern = re.compile(r"(.*ADAS.*)_\d+\.pack$")
        seen_common_parts = set()
        filtered_paths = []
        for path in pack_list:
            # 提取文件的公共部分
            match = pattern.match(path)
            if match:
                common_part = match.group(1)  # 提取公共部分
                if common_part not in seen_common_parts:
                    seen_common_parts.add(common_part)  # 记录已经遇到的公共部分
                    filtered_paths.append(path)  # 添加到结果列表中
        return filtered_paths
