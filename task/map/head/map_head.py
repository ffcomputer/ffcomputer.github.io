from task.base.base_head import BaseHead
from task.base.builder import HEAD
from task.map.head.builder import build_map_head


@HEAD.register()
class MapHead(BaseHead):
    def __init__(self, vcs_range, attributes, config):
        super().__init__(vcs_range, attributes, config)
        self.sparse_head, self.seg_head = build_map_head(vcs_range, attributes, config)

    def set_qat_output(self):
        self.sparse_head.set_qat_output()

    def forward(self, data_dict, compile_model):
        if compile_model:
            query_outputs = {}
            hs, multi_layer_preds = self.sparse_head(data_dict, compile_model)
            query_outputs['query'] = hs
            if self.dequant is not None:
                return hs[-1], multi_layer_preds[-1]

            preds_dict = self.multi_layer_list_to_dict(multi_layer_preds)
            if self.seg_head is not None:
                seg_outs = self.seg_head(data_dict, compile_model)
            return query_outputs, preds_dict, seg_outs
        else:
            hs, multi_layer_preds, extra_outs = self.sparse_head(data_dict, compile_model)
            if self.seg_head is not None:
                seg_outs = self.seg_head(data_dict, compile_model)
                extra_outs.update(seg_outs)
            if not isinstance(multi_layer_preds, dict):
                preds_dict = self.multi_layer_list_to_dict(multi_layer_preds)
            else:
                preds_dict = multi_layer_preds
            for k in extra_outs.keys():
                if isinstance(extra_outs[k], list):
                    extra_outs[k] = self.multi_layer_list_to_dict(extra_outs[k])
            return hs, preds_dict, extra_outs
