import cv2
import numpy as np
import torch
import torch.nn.functional as F


def get_area_threshod_mask(label, upper_area_thresh=30, lower_area_thresh=-1,
                           ignore_index=255, mask_render_label=1):
    if isinstance(label, np.ndarray):
        img = label.copy().astype(np.uint8)
    elif isinstance(label, torch.Tensor):
        img = label.cpu().numpy().copy().astype(np.uint8)
    else:
        raise ValueError(f"Invalid input data type")

    # convert to binary with white foreground and black background
    # just consider foreground obj, set ignore region to background
    img[img == ignore_index] = 0
    img[img != 0] = 1        #convert multitype to binary

    contours, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    mask = np.zeros(img.shape, dtype=np.uint8)
    for contour in contours:
        contour_area = cv2.contourArea(contour)
        if upper_area_thresh > contour_area >= lower_area_thresh:
            cv2.fillPoly(mask, [contour], mask_render_label)
    return mask


def get_boundary_mask(label, padding=1, boundary_type="freespace_no",
                      ignore_thresh_scale=0.5, category_name_to_id=None, extra_obstacle=None):
    assert boundary_type in ["freespace_no", "freespace_yes"]

    label[label != category_name_to_id['freespace_yes']] = category_name_to_id['freespace_no']
    data = label.clone()
    if extra_obstacle is not None:
        data[extra_obstacle == category_name_to_id['freespace_no']
             ] = category_name_to_id['freespace_no']
    b, h, w = data.shape
    pad = (padding, padding, padding, padding)  # pad last two dimension
    kernel_size = 2 * padding + 1
    data = F.pad(data.float()[:, None, :, :], pad, mode="replicate")
    data = F.unfold(data, kernel_size)
    data = torch.reshape(data, (b, -1, h, w))  # (b, kernel_size**2, h, w)

    num_ignore = torch.sum(
        (data == 255).float(),
        dim=1, keepdim=False)  # (b, h, w)
    num_ignore_thresh = ignore_thresh_scale * kernel_size * kernel_size

    if boundary_type == "freespace_no":
        anchor_mask = label == category_name_to_id['freespace_no']
        not_anchor_num = torch.sum(
            (data == 0).float(), dim=1, keepdim=False)
    else:
        anchor_mask = label == category_name_to_id['freespace_yes']
        not_anchor_num = torch.sum(
            (data == 1).float(), dim=1, keepdim=False)

    bdry_mask = torch.where(
        torch.logical_and(
            torch.logical_and(num_ignore < num_ignore_thresh, anchor_mask),
            not_anchor_num > 0),
        torch.ones_like(label),
        torch.zeros_like(label))

    return bdry_mask


def dilate_mask(img, multitype_category_name_to_id):
    # img channel [batch, h, w] to [batch, 1, h, w]
    img_4d = img.unsqueeze(1)

    # general binary mask, label 1-4 to True
    binary_mask = (img_4d != multitype_category_name_to_id['freespace']) & (img_4d != 255)
    binary_mask_float = binary_mask.float()  
    
    kernel_size = 3
    padding = kernel_size // 2  # 1
    binary_mask_dilated = F.max_pool2d(binary_mask_float, kernel_size=kernel_size, 
                                     stride=1, padding=padding)

    binary_mask_dilated = (binary_mask_dilated > 0).squeeze(1)  # [batch, h, w]
    binary_mask = binary_mask.squeeze(1)  # [batch, h, w]

    dilated_areas = binary_mask_dilated & (~binary_mask)
    
    temp = img.clone()
    temp[~binary_mask] = 0 
    
    temp_4d = temp.unsqueeze(1).float() 
    max_pooled = F.max_pool2d(temp_4d, kernel_size=kernel_size, 
                             stride=1, padding=padding)
    max_pooled = max_pooled.squeeze(1).long()  
    
    img_dilated = torch.where(dilated_areas, max_pooled, img)
    
    return img_dilated