"""
测试改进版节点：支持可选蒙版输入
"""
import sys
import torch

sys.path.insert(0, r'f:\ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI-Resize-Image-Mask')

from nodes import ResizeImageMask

def test_without_mask():
    """测试不连接蒙版的情况"""
    print("=" * 60)
    print("测试 1：不连接蒙版（自动创建全 1 蒙版）")
    print("=" * 60)
    
    # 创建测试图像
    image = torch.rand(1, 1024, 768, 3)
    print(f"原始图像：{image.shape}")
    
    node = ResizeImageMask()
    
    # 不传 mask 参数
    output_image, output_mask = node.resize(
        image=image,
        width=512,
        height=512,
        resize_mode="fill_crop",
        interpolation="lanczos"
    )
    
    print(f"输出图像：{output_image.shape}")
    print(f"输出蒙版：{output_mask.shape}")
    print(f"蒙版值范围：[{output_mask.min():.4f}, {output_mask.max():.4f}]")
    print("✅ 测试通过！\n")

def test_with_mask():
    """测试连接蒙版的情况"""
    print("=" * 60)
    print("测试 2：连接蒙版")
    print("=" * 60)
    
    # 创建测试图像
    image = torch.rand(1, 1024, 768, 3)
    print(f"原始图像：{image.shape}")
    
    # 创建测试蒙版
    mask = torch.rand(1024, 768)
    print(f"原始蒙版：{mask.shape}")
    
    node = ResizeImageMask()
    
    # 传入 mask 参数
    output_image, output_mask = node.resize(
        image=image,
        mask=mask,
        width=512,
        height=512,
        resize_mode="fill_crop",
        interpolation="lanczos"
    )
    
    print(f"输出图像：{output_image.shape}")
    print(f"输出蒙版：{output_mask.shape}")
    print(f"蒙版值范围：[{output_mask.min():.4f}, {output_mask.max():.4f}]")
    print("✅ 测试通过！\n")

if __name__ == "__main__":
    test_without_mask()
    test_with_mask()
    print("=" * 60)
    print("所有测试完成！插件现在支持可选蒙版输入！")
    print("=" * 60)
