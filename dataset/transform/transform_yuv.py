import torch
import torch.nn as nn
from dataset.transform.builder import TRANSFORM
from typing import Mapping, Sequence


class BgrToYuv444V2GPU(nn.Module):
    """
    GPU Processer of BgrToYuv444V2.

    BgrToYuv444V2 implements by calling rgb2centered_yuv functions which
    has been verified to get the basically same YUV output on J5.

    Args:
        rgb_input : The input is rgb input or bgr.
        swing: "studio" for YUV studio swing (Y: -112~107,
                U, V: -112~112).
                "full" for YUV full swing (Y, U, V: -128~127).
                default is "full"
    """

    def __init__(self, rgb_input: bool = False, swing: str = "full"):
        super(BgrToYuv444V2GPU, self).__init__()
        self.rgb_input = rgb_input
        assert swing in ["studio", "full"]
        self.swing = swing

        if self.swing == "studio":
            weight = [[66, 129, 25], [-38, -74, 112], [112, -94, -18]]
            offset = [16, 128, 128]
        else:
            weight = [[77, 150, 29], [-43, -84, 127], [127, -106, -21]]
            offset = [0, 128, 128]
        if not self.rgb_input:
            weight = [w[::-1] for w in weight]
        self.weight = (
            torch.tensor(weight).to(torch.float32).unsqueeze(2).unsqueeze(3)
        )
        self.offset = (
            torch.tensor(offset).to(torch.float32).reshape(1, 3, 1, 1)
        )
        self.bias = torch.ones(3) * 128

    def _convert_color(self, input):
        input = input.to(torch.float32)
        if self.weight.device != input.device:
            self.weight = self.weight.to(input.device)
            self.bias = self.bias.to(input.device)
            self.offset = self.offset.to(input.device)
        res = torch.nn.functional.conv2d(input, self.weight, self.bias) / 256
        res += self.offset
        return res.to(torch.int32).float()

    def _to_yuv(self, img):
        centered_yuv = self._convert_color(img)
        return centered_yuv

    def __call__(self, data):
        image = data["img"] if isinstance(data, dict) else data
        ndim = image.ndim
        if ndim == 3:
            image = torch.unsqueeze(image, 0)
        if image.dtype is not torch.uint8:
            image = image.to(dtype=torch.uint8)
        if image.shape[1] == 6:
            image1 = self._convert_color(image[:, :3])
            image2 = self._convert_color(image[:, 3:])
            image = torch.cat((image1, image2), dim=1)
        else:
            image = self._convert_color(image)
        if ndim == 3:
            image = image[0]
        if isinstance(data, dict):
            data["img"] = image
            return data
        else:
            return image


@TRANSFORM.register()
class ConvertToYuv(nn.Module):
    """Convert a 'rgb format tensor' to 'yuv format tensor'.

    Args:
    rgb_input: whether the input image is in rgb format.

    """

    def __init__(self, rgb_input: bool = True):
        super(ConvertToYuv, self).__init__()
        self.convert_img_names = ["imgs"]
        self.yuv_converter = BgrToYuv444V2GPU(rgb_input=rgb_input)

    def _convert_to_yuv(self, data: Sequence):
        if isinstance(data, Sequence):
            return [self._convert_to_yuv(item) for item in data]
        else:
            return self.yuv_converter(data)

    def __call__(self, data: Mapping):
        for key in self.convert_img_names:
            if key in data:
                data[key] = self._convert_to_yuv(data[key])
        return data
