import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D
import matplotlib.image as mpimg
from PIL import Image

def plot_ego_car(plt_ax):
    """
    绘制自车并支持顺时针旋转
    
    参数:
        plt_ax: matplotlib的Axes对象
    """
    
    length = 5.0
    width = 2.0
    trans = Affine2D().rotate_deg(90) + plt_ax.transData
    ego_rect = Rectangle(
        (- length / 2,  - width / 2),  
        length,  
        width,  
        angle=np.degrees(0.0),
        fill=True,
        linestyle='-',
        linewidth=0.8,
        label='Ego Vehicle',
        zorder=100,
        edgecolor="red",
        facecolor="red",
        alpha=0.5,
        transform=trans,
    )
    plt_ax.add_patch(ego_rect)
    return plt_ax

def plot_ego_planning(
    plt_ax,
    trajectory_obj, 
    is_gt, 
    show_topk=1,
    color_map=None,
    line_width=0.8,
    alpha=1.0,
    show_confidence=True
):
    """
    在 matplotlib 坐标轴上绘制自车规划轨迹
    
    参数:
        plt_ax: matplotlib Axes 对象
        trajectory_obj: 轨迹数据对象
        is_gt: 是否为真实轨迹
        show_topk: 显示置信度最高的前 k 条预测轨迹
        color_map: 轨迹颜色映射，默认为 None
        line_width: 轨迹线宽
        alpha: 轨迹透明度
        show_confidence: 是否显示置信度信息
        
    """
    if is_gt:
        has_key = 'trajectory_X' in trajectory_obj and 'trajectory_Y' in trajectory_obj
    else:
        has_key = 'trajectory_X_0' in trajectory_obj and 'trajectory_Y_0' in trajectory_obj
    
    if not has_key:
        return
    
    if color_map is None:
        color_map = {
            'gt': 'black',
            'pred': 'purple'
        }
    trans = Affine2D().rotate_deg(90) + plt_ax.transData
    if not is_gt:
        trajectory_conf = trajectory_obj.get('trajectory_conf', [])
        num_trajectories = len(trajectory_conf)
        idx_conf_list = [(traj_idx, trajectory_conf[traj_idx]) for traj_idx in range(num_trajectories)]
        sorted_trajectory_conf = sorted(idx_conf_list, key=lambda x: x[1], reverse=True)
        show_topk = min(show_topk, num_trajectories)
        show_topk = max(show_topk, 1)
        sorted_trajectory_conf = sorted_trajectory_conf[:show_topk]
                
        for i, (traj_idx, conf) in enumerate(sorted_trajectory_conf):
            x_key = f'trajectory_X_{traj_idx}'
            y_key = f'trajectory_Y_{traj_idx}'
            
            if x_key in trajectory_obj and y_key in trajectory_obj:
                trajectory_X = trajectory_obj[x_key]
                trajectory_Y = trajectory_obj[y_key]
                color = color_map['pred'](conf) if callable(color_map['pred']) else color_map['pred']
                plt_ax.plot(
                    trajectory_X,
                    trajectory_Y,
                    linewidth=line_width * 2,
                    color=color_map['pred'],
                    alpha=alpha,
                    transform=trans,
                    label=f'Planning Prediction #{traj_idx} (conf: {conf:.2f})' if show_confidence else f'Planning Prediction #{traj_idx}'
                )
                
    else:
        trajectory_X = trajectory_obj['trajectory_X']
        trajectory_Y = trajectory_obj['trajectory_Y']
        
        plt_ax.plot(
            trajectory_X,
            trajectory_Y,
            linewidth=line_width,
            color=color_map['gt'],
            alpha=alpha,
            transform=trans,
            linestyle=':',
            label='Planning Trajectory Ground Truth'
        )
        
    if show_confidence or is_gt:
        plt_ax.legend()


def plot_guideline(
    plt_ax,
    trajectory_obj, 
    is_gt, 
    show_topk=1,
    color_map=None,
    line_width=0.8,
    alpha=1.0,
    show_confidence=True
):
    """
    在 matplotlib 坐标轴上绘制自车规划轨迹
    
    参数:
        plt_ax: matplotlib Axes 对象
        trajectory_obj: 轨迹数据对象
        is_gt: 是否为真实轨迹
        show_topk: 显示置信度最高的前 k 条预测轨迹
        color_map: 轨迹颜色映射，默认为 None
        line_width: 轨迹线宽
        alpha: 轨迹透明度
        show_confidence: 是否显示置信度信息
    """
    # 检查轨迹数据是否存在
    trans = Affine2D().rotate_deg(90) + plt_ax.transData
    if is_gt:
        has_key = 'trajectory_X' in trajectory_obj and 'trajectory_Y' in trajectory_obj
    else:
        has_key = 'trajectory_X_0' in trajectory_obj and 'trajectory_Y_0' in trajectory_obj
    
    if not has_key:
        return
    
    if color_map is None:
        color_map = {
            'gt': 'red',
            'pred': 'pink'
        }
    
    if not is_gt:
        trajectory_conf = trajectory_obj.get('trajectory_conf', [])
        num_trajectories = len(trajectory_conf)
        idx_conf_list = [(traj_idx, trajectory_conf[traj_idx]) for traj_idx in range(num_trajectories)]
        sorted_trajectory_conf = sorted(idx_conf_list, key=lambda x: x[1], reverse=True)
        show_topk = min(show_topk, num_trajectories)
        show_topk = max(show_topk, 1)
        sorted_trajectory_conf = sorted_trajectory_conf[:show_topk]
                
        for _, (traj_idx, conf) in enumerate(sorted_trajectory_conf):
            x_key = f'trajectory_X_{traj_idx}'
            y_key = f'trajectory_Y_{traj_idx}'
            
            if x_key in trajectory_obj and y_key in trajectory_obj:
                trajectory_X = trajectory_obj[x_key]
                trajectory_Y = trajectory_obj[y_key]
                color = color_map['pred'](conf) if callable(color_map['pred']) else color_map['pred']
                plt_ax.plot(
                    trajectory_X,
                    trajectory_Y,
                    linewidth=line_width * 2,
                    color=color,
                    alpha=alpha,
                    transform = trans,
                    label=f'Logic Line Prediction #{traj_idx} (conf: {conf:.2f})' if show_confidence else f'Logic Line Prediction #{traj_idx}'
                )
                
    else:
        trajectory_X = trajectory_obj['trajectory_X']
        trajectory_Y = trajectory_obj['trajectory_Y']
        plt_ax.plot(
            trajectory_X,
            trajectory_Y,
            linewidth=line_width,
            color=color_map['gt'],
            alpha=alpha,
            linestyle='--',
            transform=trans,
            label='Logic Line Ground Truth'
        )
        
    if show_confidence or is_gt:
        plt_ax.legend()        

def plot_navi_line(
    plt_ax,
    navi_info,
    color_navi="green",
    line_width=1.5,
    navi_scale_ratio = 0.01,
):
    """
    在 matplotlib 坐标轴上绘制导航线
    
    参数:
        plt_ax: matplotlib Axes 对象
        navi_info: 导航线信息 [BS, 1024, 3]
        color_map: 轨迹颜色映射，默认为 None
        line_width: 轨迹线宽
        navi_scale_ratio: 导航线缩放比例
    """
    trans = Affine2D().rotate_deg(90) + plt_ax.transData
    navi_coords, valid = navi_info[:, :2], navi_info[:, -1]
    valid_navi_coords = navi_coords[valid == 1]
    
    plt_ax.plot(
        valid_navi_coords[:, 0] * 1 / navi_scale_ratio,
        valid_navi_coords[:, 1] * 1 / navi_scale_ratio,
        linewidth = line_width,
        color = color_navi,
        transform=trans,
        linestyle='--',
        label='Navigation Routes'
    )
    
    return plt_ax


def plot_map_lines(
    plt_ax, 
    polyline_obj, 
    category_id_to_name, 
    line_width=0.8,

):
    # Define color and linestyle mappings
    color_map = {
        0: "#404040",    # LINECOLOR_WHITE
        1: "yellow",     # LINECOLOR_YELLOW
        2: "#808080",    # LINECOLOR_GRAY
        3: "brown",      # LINECOLOR_BROWN
        4: "black",      # LINECOLOR_BLACK
        5: "cyan",       # LINECOLOR_CYAN
        6: "red",        # LINECOLOR_RED

    }
    trans = Affine2D().rotate_deg(90) + plt_ax.transData
    polyline_pts = polyline_obj['pts']  # [L, 2]
    category_name = category_id_to_name[polyline_obj['category']]
    # print(category_name)
    if category_name == 'roadedge':
        polyline_color = color_map[3]
        plt_ax.plot(
            polyline_pts[:, 0], polyline_pts[:, 1], 
            color=polyline_color, 
            linewidth=line_width, 
            linestyle='solid',
            transform=trans,
        )
            
    elif category_name == 'lane':
        for i in range(len(polyline_pts)):
            if i >= len(polyline_pts) - 1:
                continue  # skip last point for line-based drawing
            # Get color
            cur_color_idx = polyline_obj.get('laneline_color', [2]*len(polyline_pts))[i]
            polyline_color = color_map.get(cur_color_idx, color_map[2])
            # Get type
            cur_type = polyline_obj['laneline_type'][i]
            next_type = polyline_obj['laneline_type'][i+1]
            p1 = np.array(polyline_pts[i])
            p2 = np.array(polyline_pts[i+1])
            if cur_type == 0:  # Solid line
                if next_type == cur_type:
                    plt_ax.plot(
                        [p1[0], p2[0]], [p1[1], p2[1]], 
                        color=polyline_color, 
                        linewidth=line_width, 
                        linestyle='solid',
                        transform=trans,
                    )
                else:
                    plt_ax.plot(
                        [p1[0], p2[0]], [p1[1], p2[1]], 
                        color=polyline_color, 
                        linewidth=line_width, 
                        linestyle='-.',
                        transform=trans,
                    )

            elif cur_type == 1:  # Dashed line
                plt_ax.plot(
                    [p1[0], p2[0]], [p1[1], p2[1]], 
                    color=polyline_color, 
                    linewidth=line_width, 
                    linestyle='dashed',
                    transform=trans,
                )

            elif cur_type == 2:  # Arrowed line
                direction = p2 - p1
                norm = np.linalg.norm(direction)
                if norm > 1e-5:
                    plt_ax.arrow(
                        p1[0], 
                        p1[1], 
                        direction[0], 
                        direction[1],
                        color=polyline_color, 
                        width=0.05, 
                        head_width=0.2, 
                        length_includes_head=True,
                        transform=trans,
                    )

            elif cur_type == 3:
                direction = p2 - p1
                norm = np.linalg.norm(direction)
                if norm > 1e-5:
                    tip_length = 0.5
                    tip_angle = np.deg2rad(45)

                    # Unit direction
                    d = direction / norm
                    left_dir = np.array([
                        np.cos(tip_angle) * d[0] - np.sin(tip_angle) * d[1],
                        np.sin(tip_angle) * d[0] + np.cos(tip_angle) * d[1]
                    ])
                    right_dir = np.array([
                        np.cos(-tip_angle) * d[0] - np.sin(-tip_angle) * d[1],
                        np.sin(-tip_angle) * d[0] + np.cos(-tip_angle) * d[1]
                    ])

                    left_tip = p2 - tip_length * left_dir
                    right_tip = p2 - tip_length * right_dir

                    plt_ax.plot(
                        [p2[0], left_tip[0]], [p2[1], left_tip[1]], 
                        color=polyline_color, 
                        linewidth=line_width,
                        transform=trans,
                    )
                    plt_ax.plot(
                        [p2[0], right_tip[0]], [p2[1], right_tip[1]], 
                        color=polyline_color, 
                        linewidth=line_width,
                        transform=trans,
                    )
    elif category_name == 'arrow':
        pass
        # arrow_type = polyline_obj.get('arrow_type', 0)
        # img = mpimg.imread(f'assets/imgs/{arrow_type}.jpg')
        # start = polyline_pts[0]
        # end = polyline_pts[-1]
        # mid_pt = (start + end) / 2
        # img_pil = Image.fromarray(img.astype(np.uint8))
        # edge = end - start
        # target_h = np.linalg.norm(edge)
        # image_h, image_w = img_pil.shape
        
        # edge = end - start
        # h = np.linalg.norm(edge)    
        # yaw = polyline_obj['arrow_yaw']
        # degrees = np.degrees(yaw)
        # img_pil = Image.fromarray(img.astype(np.uint8))
        # rotated_img = img_pil.rotate(degrees, expand=True, resample=Image.BICUBIC)


    elif category_name == 'stopline':
        polyline_color = color_map[4]
        plt_ax.plot(
            polyline_pts[:, 0], polyline_pts[:, 1], 
            color=polyline_color, 
            linewidth=line_width, 
            linestyle='solid',
            transform=trans,
        )
    elif category_name == 'crosswalk':
        polyline_color = color_map[5]
        if polyline_pts.shape[0] > 0:
            st_pts = polyline_pts[0:1]
            polyline_pts = np.vstack([polyline_pts, st_pts])
        plt_ax.fill(
            polyline_pts[:, 0], polyline_pts[:, 1], 
            polyline_color, 
            alpha=0.3,
            transform=trans,
        )
        plt_ax.plot(
            polyline_pts[:, 0], polyline_pts[:, 1], 
            color=polyline_color, 
            linewidth=line_width, 
            linestyle='solid',
            transform=trans,
        )
    elif category_name == 'noparking':
        polyline_color = color_map[6]
        plt_ax.plot(
            polyline_pts[:, 0], polyline_pts[:, 1], 
            color=polyline_color, 
            linewidth=line_width, 
            linestyle='solid',
            transform=trans,
        )        
    elif category_name == 'speedbump':
        polyline_color = color_map[1]
        plt_ax.plot(
            polyline_pts[:, 0], polyline_pts[:, 1], 
            color=polyline_color, 
            linewidth=line_width, 
            linestyle='solid',
            transform=trans,
        ) 
    return plt_ax

def plot_obstacle_bbox(
    plt_ax, 
    bbox_obj, 
    line_width=0.8,
):
    # category = bbox_obj['category']
    x, y = bbox_obj['X'], bbox_obj['Y']
    vx, vy = bbox_obj["vx"], bbox_obj["vy"]
    l, w, h = bbox_obj['L'], bbox_obj['W'], bbox_obj['H']
    yaw = bbox_obj['yaw']
    trans = Affine2D().rotate_deg(90) + plt_ax.transData
    obs_rect = Rectangle(
        calculate_left_bottom(x, y, yaw, l, w),
        l,
        w,
        angle=np.degrees(yaw),  # 应用偏航角
        fill=True,
        edgecolor="gray",
        facecolor="gray",
        linestyle='-',
        linewidth=line_width,
        alpha=0.5,
        # label=f'Obstacle {track_id}',
        transform=trans
    )
    plt_ax.add_patch(obs_rect)
    plt_ax.arrow(
        x, y, 
        vx * 0.8 , vy * 0.8, 
        head_width=0.2, 
        head_length=0.3, 
        color='gray', 
        linewidth=line_width,
        transform=trans
    )

    return plt_ax

def calculate_left_bottom(x, y, yaw, l, w):
    # 计算偏移量
    delta_x = -l / 2 * np.cos(yaw) + w / 2 * np.sin(yaw)
    delta_y = -l / 2 * np.sin(yaw) - w / 2 * np.cos(yaw)
    
    # 计算左下角坐标
    left_bottom_x = x + delta_x
    left_bottom_y = y + delta_y
    
    return left_bottom_x, left_bottom_y


def add_image_to_figure(fig, img, position, title="", hide_axis=True, scale=0.5):
    # print(title, "position: ", position)
    if img is None:
        img = np.ones((100, 100, 3), dtype=np.uint8) * 255

    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    resized_img = img.resize((int(img.width * scale), int(img.height * scale)))
    ax_img = fig.add_axes(position)
    ax_img.imshow(resized_img)
    ax_img.set_title(title, fontsize=6, pad = -50)
    if hide_axis:
        ax_img.axis('off')
        
        
def add_all_images_to_figure(fig, images):
    # 定义画布尺寸和边距
    center_pos_w = 1.13
    delta_w = 0.13
    left_pos = center_pos_w - 2 * delta_w + 0.05
    right_pos = center_pos_w + 2 * delta_w - 0.05

    base_height = 0.55
    delta_height = 0.15
    fig_width = 0.2
    
    import cv2
    for cam_id in images:
        cur_cam_img = images[cam_id]
        cur_cam_img = 128 + 128 * cur_cam_img
        cur_cam_img = np.transpose(cur_cam_img, (1, 2, 0))
        cur_cam_img = cur_cam_img.astype(np.uint8)
        cur_cam_img = cv2.cvtColor(cur_cam_img, cv2.COLOR_YUV2RGB)
        
        if not (cam_id == 'camera_front_30fov' and 'fisheye_front' in images):
            cur_cam_img = cv2.resize(cur_cam_img, (960, 540))
        images[cam_id] = cur_cam_img

        if "front" in cam_id and "left" not in cam_id and "right" not in cam_id:
            # print(f"Adding front camera: {cam_id}")
            add_image_to_figure(
                fig, cur_cam_img, 
                position=[
                    center_pos_w, base_height,  
                    fig_width, fig_width,
                ], 
                title="cam_front"
            )
        
        elif "front_left" in cam_id:            
            # print(f"Adding front left camera: {cam_id}")
            add_image_to_figure(
                fig, cur_cam_img, 
                position=[
                    left_pos, base_height, 
                    fig_width, fig_width
                ], 
                title="cam_front_left"
            )

        elif "front_right" in cam_id:            
            # print(f"Adding front right camera: {cam_id}")
            add_image_to_figure(
                fig, cur_cam_img, 
                position=[
                    right_pos, base_height, 
                    fig_width, fig_width
                ], 
                title="cam_front_right"
            )
        
        elif "rear_left" in cam_id:
            # print(f"Adding rear left camera: {cam_id}")
            add_image_to_figure(
                fig, cur_cam_img, 
                position=[
                    left_pos, base_height - delta_height * 1, 
                    fig_width, fig_width
                ], title="cam_rear_left")

        elif "rear_right" in cam_id:
            # print(f"Adding rear right camera: {cam_id}")
            add_image_to_figure(
                fig, cur_cam_img, 
                position=[
                    right_pos, base_height - delta_height * 1, 
                    fig_width, fig_width
                ], 
                title="cam_rear_right"
            )
            
        elif "rear" in cam_id:
            # print(f"Adding rear camera: {cam_id}")
            add_image_to_figure(
                fig, cur_cam_img, 
                position=[
                    center_pos_w, base_height - delta_height * 1, 
                    fig_width, fig_width
                ], 
                title="cam_rear"
            )
        else:
            print(f"Skipping unknown camera: {cam_id}")