"""
Resize 图像和蒙版同步调整节点
用于同时调整图像和对应蒙版的尺寸，保持两者同步
"""

import torch
import torch.nn.functional as F


class ResizeImageMask:
    """
    图像和蒙版同步调整节点
    
    功能：
    - 同时调整图像和蒙版的尺寸
    - 支持多种调整模式（缩放、裁剪等）
    - 支持多种插值算法
    """
    
    def __init__(self):
        """初始化节点"""
        pass
    
    @classmethod
    def INPUT_TYPES(cls):
        """
        定义节点的输入参数
        
        返回:
            dict: 包含输入参数配置的字典
        """
        return {
            "required": {
                # 图像输入参数
                "image": (
                    "IMAGE",  # 输入类型：图像
                    {"label": "image"}  # 参数标签
                ),
                # 宽度设置
                "width": (
                    "INT",  # 输入类型：整数
                    {
                        "default": 512,  # 默认值
                        "min": 64,  # 最小值
                        "max": 4096,  # 最大值
                        "step": 64,  # 步进值
                        "display": "number",  # 显示方式
                        "label": "width"  # 参数标签
                    }
                ),
                # 高度设置
                "height": (
                    "INT",  # 输入类型：整数
                    {
                        "default": 512,  # 默认值
                        "min": 64,  # 最小值
                        "max": 4096,  # 最大值
                        "step": 64,  # 步进值
                        "display": "number",  # 显示方式
                        "label": "height"  # 参数标签
                    }
                ),
                # 调整模式
                "resize_mode": (
                    [  # 可选模式列表
                        "stretch",      # 拉伸模式：直接拉伸到目标尺寸
                        "fill_crop",    # 填充裁剪模式：保持比例填充后裁剪
                        "fit_contain",  # 适应包含模式：保持比例适应目标尺寸
                        "fit_fill",     # 适应填充模式：保持比例适应并填充空白
                    ],
                    {
                        "default": "fill_crop",  # 默认模式
                        "label": "resize_mode"  # 参数标签
                    }
                ),
                # 插值算法
                "interpolation": (
                    [  # 可选插值算法列表
                        "lanczos",      # Lanczos 插值：高质量，适合图像缩放
                        "bilinear",     # 双线性插值：速度快，质量中等
                        "bicubic",      # 双三次插值：质量较高
                        "nearest",      # 最近邻插值：速度最快，质量较低
                    ],
                    {
                        "default": "lanczos",  # 默认插值算法
                        "label": "interpolation"  # 参数标签
                    }
                ),
            },
            "optional": {
                # 蒙版输入参数（可选）
                "mask": (
                    "MASK",  # 输入类型：蒙版
                    {"label": "mask"}  # 参数标签
                ),
            }
        }
    
    # 定义节点类别
    CATEGORY = "image/transform"
    
    # 定义节点唯一标识符
    RETURN_NAMES = ("IMAGE", "MASK")
    
    # 定义返回值类型
    RETURN_TYPES = ("IMAGE", "MASK")
    
    # 定义节点功能函数
    FUNCTION = "resize"
    
    def resize(self, image, width, height, resize_mode, interpolation, mask=None):
        """
        调整图像和蒙版的尺寸
        
        参数:
            image: 输入的图像张量，形状为 [B, H, W, C]
            width: 目标宽度
            height: 目标高度
            resize_mode: 调整模式
            interpolation: 插值算法
            mask: 输入的蒙版张量，形状为 [H, W] 或 [B, H, W]（可选）
        
        返回:
            tuple: (调整后的图像，调整后的蒙版)
        """
        # 获取输入图像的尺寸信息
        # image 形状：[batch_size, height, width, channels]
        batch_size = image.shape[0]  # 批次大小
        orig_height = image.shape[1]  # 原始高度
        orig_width = image.shape[2]   # 原始宽度
        channels = image.shape[3]     # 通道数
        
        # 如果没有提供蒙版，创建一个全 1 的蒙版（表示全部保留）
        if mask is None:
            mask = torch.ones(orig_height, orig_width, dtype=image.dtype, device=image.device)
        
        # 处理蒙版的维度
        # 如果蒙版是 2D [H, W]，扩展到 4D [B, H, W, 1]
        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0).unsqueeze(-1)  # 添加批次维度和通道维度
        elif len(mask.shape) == 3:
            mask = mask.unsqueeze(-1)  # 添加通道维度
        
        # 确保蒙版的批次大小与图像一致
        if mask.shape[0] != batch_size:
            mask = mask.expand(batch_size, -1, -1, -1)
        
        # 将图像和蒙版从 NHWC 格式转换为 NCHW 格式（PyTorch 默认格式）
        # NHWC: [batch, height, width, channels]
        # NCHW: [batch, channels, height, width]
        image = image.permute(0, 3, 1, 2)  # 重新排列维度
        mask = mask.permute(0, 3, 1, 2)
        
        # 根据不同的调整模式处理图像和蒙版
        if resize_mode == "stretch":
            # 拉伸模式：直接拉伸到目标尺寸，不保持宽高比
            image_resized = self._resize_tensor(
                image, width, height, interpolation
            )
            mask_resized = self._resize_tensor(
                mask, width, height, "nearest"  # 蒙版使用最近邻插值保持边缘清晰
            )
        
        elif resize_mode == "fill_crop":
            # 填充裁剪模式：保持比例填充后裁剪到目标尺寸
            image_resized = self._resize_fill_crop(
                image, width, height, interpolation
            )
            mask_resized = self._resize_fill_crop(
                mask, width, height, "nearest"
            )
        
        elif resize_mode == "fit_contain":
            # 适应包含模式：保持比例适应目标尺寸，可能有空白区域
            image_resized = self._resize_fit_contain(
                image, width, height, interpolation
            )
            mask_resized = self._resize_fit_contain(
                mask, width, height, "nearest"
            )
        
        elif resize_mode == "fit_fill":
            # 适应填充模式：保持比例适应并填充空白到目标尺寸
            image_resized = self._resize_fit_fill(
                image, width, height, interpolation
            )
            mask_resized = self._resize_fit_fill(
                mask, width, height, "nearest"
            )
        
        # 将结果从 NCHW 格式转换回 NHWC 格式
        image_resized = image_resized.permute(0, 2, 3, 1)
        mask_resized = mask_resized.permute(0, 2, 3, 1)
        
        # 压缩蒙版维度，移除通道维度
        # 从 [B, H, W, 1] 变回 [B, H, W] 或 [H, W]
        mask_resized = mask_resized.squeeze(-1)
        
        # 如果原始蒙版是 2D 的，也返回 2D
        if len(mask.shape) == 2 and batch_size == 1:
            mask_resized = mask_resized.squeeze(0)
        
        return (image_resized, mask_resized)
    
    def _resize_tensor(self, tensor, target_width, target_height, interpolation):
        """
        直接使用指定的插值算法调整张量尺寸
        
        参数:
            tensor: 输入张量，NCHW 格式 [B, C, H, W]
            target_width: 目标宽度
            target_height: 目标高度
            interpolation: 插值算法名称
        
        返回:
            torch.Tensor: 调整尺寸后的张量
        """
        # 根据插值算法名称选择对应的 PyTorch 插值模式
        if interpolation == "lanczos":
            mode = "bilinear"  # PyTorch 没有直接的 Lanczos，使用双线性近似
            antialias = True   # 启用抗锯齿以获得更好的质量
            align_corners = False  # 只对 linear/bilinear/bicubic/trilinear 有效
        elif interpolation == "bilinear":
            mode = "bilinear"
            antialias = False
            align_corners = False
        elif interpolation == "bicubic":
            mode = "bicubic"
            antialias = False
            align_corners = False
        elif interpolation == "nearest":
            # nearest 模式不支持 align_corners 和 antialias 参数
            resized = F.interpolate(
                tensor,
                size=(target_height, target_width)
            )
            return resized
        else:
            mode = "bilinear"
            antialias = False
            align_corners = False
        
        # 使用 PyTorch 的 interpolate 函数调整尺寸
        resized = F.interpolate(
            tensor,
            size=(target_height, target_width),  # 注意：先高度后宽度
            mode=mode,
            align_corners=align_corners,  # 不对齐角点，避免边缘伪影
            antialias=antialias   # 是否启用抗锯齿
        )
        
        return resized
    
    def _resize_fill_crop(self, tensor, target_width, target_height, interpolation):
        """
        填充裁剪模式：保持比例填充后裁剪到目标尺寸
        
        工作原理：
        1. 计算目标宽高比和原始宽高比
        2. 如果目标更宽，则先缩放到目标宽度，然后从高度方向裁剪
        3. 如果目标更高，则先缩放到目标高度，然后从宽度方向裁剪
        
        参数:
            tensor: 输入张量，NCHW 格式
            target_width: 目标宽度
            target_height: 目标高度
            interpolation: 插值算法
        
        返回:
            torch.Tensor: 调整并裁剪后的张量
        """
        # 获取原始尺寸
        orig_height = tensor.shape[2]
        orig_width = tensor.shape[3]
        
        # 计算宽高比
        target_ratio = target_width / target_height  # 目标宽高比
        orig_ratio = orig_width / orig_height        # 原始宽高比
        
        if target_ratio > orig_ratio:
            # 目标更宽：先缩放到目标宽度，然后裁剪高度
            scale_factor = target_width / orig_width
            new_width = target_width
            new_height = int(orig_height * scale_factor)
            
            # 缩放
            resized = self._resize_tensor(tensor, new_width, new_height, interpolation)
            
            # 从中间裁剪高度
            start_y = (new_height - target_height) // 2
            end_y = start_y + target_height
            resized = resized[:, :, start_y:end_y, :]
        else:
            # 目标更高：先缩放到目标高度，然后裁剪宽度
            scale_factor = target_height / orig_height
            new_height = target_height
            new_width = int(orig_width * scale_factor)
            
            # 缩放
            resized = self._resize_tensor(tensor, new_width, new_height, interpolation)
            
            # 从中间裁剪宽度
            start_x = (new_width - target_width) // 2
            end_x = start_x + target_width
            resized = resized[:, :, :, start_x:end_x]
        
        return resized
    
    def _resize_fit_contain(self, tensor, target_width, target_height, interpolation):
        """
        适应包含模式：保持比例适应目标尺寸，可能有空白区域
        
        工作原理：
        1. 计算缩放比例，使得图像完全包含在目标尺寸内
        2. 缩放图像，保持原始比例
        3. 空白区域用黑色（0 值）填充
        
        参数:
            tensor: 输入张量，NCHW 格式
            target_width: 目标宽度
            target_height: 目标高度
            interpolation: 插值算法
        
        返回:
            torch.Tensor: 调整后的张量，空白区域填充为 0
        """
        # 获取原始尺寸
        orig_height = tensor.shape[2]
        orig_width = tensor.shape[3]
        
        # 计算缩放比例（取较小的比例以确保完全包含）
        scale = min(target_width / orig_width, target_height / orig_height)
        
        # 计算缩放后的尺寸
        new_width = int(orig_width * scale)
        new_height = int(orig_height * scale)
        
        # 缩放图像
        resized = self._resize_tensor(tensor, new_width, new_height, interpolation)
        
        # 创建目标尺寸的全零张量（空白区域）
        result = torch.zeros(
            (tensor.shape[0], tensor.shape[1], target_height, target_width),
            dtype=tensor.dtype,
            device=tensor.device
        )
        
        # 计算居中位置
        start_y = (target_height - new_height) // 2
        start_x = (target_width - new_width) // 2
        
        # 将缩放后的图像放到结果张量的中间
        result[:, :, start_y:start_y + new_height, start_x:start_x + new_width] = resized
        
        return result
    
    def _resize_fit_fill(self, tensor, target_width, target_height, interpolation):
        """
        适应填充模式：保持比例适应并填充空白到目标尺寸
        
        与 fit_contain 类似，但确保完全填满目标尺寸，
        通过缩放使得图像覆盖整个目标区域，可能会有部分图像被裁剪
        
        参数:
            tensor: 输入张量，NCHW 格式
            target_width: 目标宽度
            target_height: 目标高度
            interpolation: 插值算法
        
        返回:
            torch.Tensor: 调整后的张量
        """
        # 获取原始尺寸
        orig_height = tensor.shape[2]
        orig_width = tensor.shape[3]
        
        # 计算缩放比例（取较大的比例以确保完全覆盖）
        scale = max(target_width / orig_width, target_height / orig_height)
        
        # 计算缩放后的尺寸
        new_width = int(orig_width * scale)
        new_height = int(orig_height * scale)
        
        # 缩放图像
        resized = self._resize_tensor(tensor, new_width, new_height, interpolation)
        
        # 计算居中裁剪位置
        start_y = (new_height - target_height) // 2
        start_x = (new_width - target_width) // 2
        
        # 裁剪到目标尺寸
        cropped = resized[:, :, start_y:start_y + target_height, start_x:start_x + target_width]
        
        return cropped
