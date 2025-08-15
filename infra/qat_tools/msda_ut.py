from horizon_plugin_pytorch.nn import MultiScaleDeformableAttention
from model.msda.base_msda import HorizonMultiScaleDeformableAttention
import torch
import copy
import os
from infra.qat_tools.common import cosine_dist
torch.manual_seed(3)

if __name__ == "__main__":
    ##### check bevformer
    feats_size = ((240, 96), (120, 96), (120, 96), (120, 96), (120, 96), (120, 80),
                  (120, 96), (120, 96), (120, 96), (120, 96), (120, 96), (120, 80),
                  (120, 96), (120, 96), (120, 96), (120, 96), (120, 96), (120, 80),
                  (120, 96), (120, 96), (120, 96), (120, 96), (120, 96), (120, 80),)
    d_model, n_heads, n_levels, n_points = 256, 8, 24, 1
    cs_att = HorizonMultiScaleDeformableAttention(
        d_model, n_heads, n_levels, n_points, batch_first=True, grid_align_num=25,
        feats_size=feats_size, num_views=n_levels//4,
    ).cuda()
    ori_s = MultiScaleDeformableAttention(
        d_model, n_heads, n_levels, n_points, batch_first=True
    ).cuda()

    state_dict = ori_s.state_dict()
    state_dict_modify = {}

    for k, v in state_dict.items():
        state_dict_modify[k] = v

    miss_key, unexpect_key = cs_att.load_state_dict(
        state_dict_modify, strict=False
    )
    print("====miss_key====", miss_key)
    print("====unexpect_key====", unexpect_key)

    ckpt_dir = "/horizon-bucket/carizon_perception_model/Bev/VW_algorithm/02_perception/03_data_model/rongdi.yu"
    query = torch.load(os.path.join(ckpt_dir, "msda_pt/with_pos_embed.pt"))
    src = torch.load(os.path.join(ckpt_dir, "msda_pt/src.pt"))
    reference_points = torch.load(os.path.join(ckpt_dir, "msda_pt/reference_points.pt"))
    spatial_shapes = torch.load(os.path.join(ckpt_dir, "msda_pt/src_spatial_shapes.pt"))

    query_copy = copy.deepcopy(query)
    src_copy = copy.deepcopy(src)
    reference_points_copy = copy.deepcopy(reference_points)
    spatial_shapes_copy = copy.deepcopy(spatial_shapes)
    cs_att.eval()
    ori_s.eval()
    with torch.no_grad():
        # cs_att.switch_to_deploy()
        output = cs_att(
            query_copy,
            value=src_copy[:, :78720, :],
            reference_points=reference_points_copy,
            spatial_shapes=spatial_shapes_copy,
        )
        out_delay = ori_s(
            query,
            value=src,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
        )
        similarity = cosine_dist(output.cpu().numpy(), out_delay.cpu().numpy())
        print("cosine_dist: ", similarity)
        torch.testing.assert_close(output, out_delay) 
    
    ##### check head msda
    feats_size = [[280, 340]]
    d_model, n_heads, n_levels, n_points = 256, 8, 1, 2
    cs_att = HorizonMultiScaleDeformableAttention(
        d_model, n_heads, n_levels, n_points, batch_first=True, grid_align_num=25,
        feats_size=feats_size
    ).cuda()
    ori_s = MultiScaleDeformableAttention(
        d_model, n_heads, n_levels, n_points, batch_first=True
    ).cuda()

    state_dict = ori_s.state_dict()
    state_dict_modify = {}

    for k, v in state_dict.items():
        state_dict_modify[k] = v

    miss_key, unexpect_key = cs_att.load_state_dict(
        state_dict_modify, strict=False
    )
    print("====miss_key====", miss_key)
    print("====unexpect_key====", unexpect_key)

    ckpt_dir = "/horizon-bucket/carizon_perception_model/Bev/VW_algorithm/02_perception/03_data_model/rongdi.yu"
    query_1 = torch.load(os.path.join(ckpt_dir, "msda_pt/with_pos_embed.pt"))
    src_1 = torch.load(os.path.join(ckpt_dir, "msda_pt/src.pt"))
    reference_points_1 = torch.load(os.path.join(ckpt_dir, "msda_pt/reference_points.pt"))

    query = query_1[:, :600, :]
    src = src_1[:, :95200, :]
    reference_points = reference_points_1[:, :600, 0, :].unsqueeze(2)
    spatial_shapes = torch.tensor([[340, 280]]).to(query_1.device)
    
    query_copy2 = copy.deepcopy(query)
    src_copy2 = copy.deepcopy(src)
    reference_points_copy2 = copy.deepcopy(reference_points)
    spatial_shapes_copy2 = copy.deepcopy(spatial_shapes)
    cs_att.eval()
    ori_s.eval()
    with torch.no_grad():
        out_delay = ori_s(
            query,
            value=src,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
        )

        # cs_att.switch_to_deploy()
        output_s = cs_att(
            query_copy2,
            value=src_copy2,
            identity=None,
            reference_points=reference_points_copy2,
            spatial_shapes=spatial_shapes_copy2,
        )
        similarity = cosine_dist(output_s.cpu().numpy(), out_delay.cpu().numpy())
        print("cosine_dist: ", similarity)
        torch.testing.assert_close(output_s, out_delay)
