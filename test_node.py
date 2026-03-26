"""
测试脚本：验证 ResizeImageMask 节点功能
"""
import sys
import torch

# 添加插件路径
sys.path.insert(0, r'f:\ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI-Resize-Image-Mask')

from nodes import ResizeImageMask

def test_resize():
    """测试 Resize 节点"""
    print("=" * 50)
    print("开始测试 ResizeImageMask 节点")
    print("=" * 50)
    
    # 创建测试数据
    # 图像：[1, 1024, 768, 3] - 1 张 1024x768 的 RGB 图像
    batch_size = 1
    orig_height = 1024
    orig_width = 768
    channels = 3
    
    # 创建随机图像张量 (值在 0-1 之间)
    image = torch.rand(batch_size, orig_height, orig_width, channels)
    print(f"原始图像尺寸：{image.shape} -> [B={batch_size}, H={orig_height}, W={orig_width}, C={channels}]")
    
    # 创建随机蒙版张量 (值在 0-1 之间)
    mask = torch.rand(orig_height, orig_width)
    print(f"原始蒙版尺寸：{mask.shape} -> [H={orig_height}, W={orig_width}]")
    
    # 创建节点实例
    node = ResizeImageMask()
    
    # 测试参数
    target_width = 512
    target_height = 512
    resize_mode = "fill_crop"
    interpolation = "lanczos"
    
    print(f"\n目标尺寸：{target_width}x{target_height}")
    print(f"调整模式：{resize_mode}")
    print(f"插值算法：{interpolation}")
    print("\n执行 resize 操作...")
    
    try:
        # 执行 resize
        output_image, output_mask = node.resize(
            image=image,
            mask=mask,
            width=target_width,
            height=target_height,
            resize_mode=resize_mode,
            interpolation=interpolation
        )
        
        print("\n" + "=" * 50)
        print("✅ 测试成功！")
        print("=" * 50)
        print(f"输出图像尺寸：{output_image.shape}")
        print(f"输出蒙版尺寸：{output_mask.shape}")
        print(f"图像值范围：[{output_image.min():.4f}, {output_image.max():.4f}]")
        print(f"蒙版值范围：[{output_mask.min():.4f}, {output_mask.max():.4f}]")
        
        return True
        
    except Exception as e:
        print("\n" + "=" * 50)
        print("❌ 测试失败！")
        print("=" * 50)
        print(f"错误类型：{type(e).__name__}")
        print(f"错误信息：{str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_all_modes():
    """测试所有调整模式"""
    print("\n\n" + "=" * 50)
    print("测试所有调整模式")
    print("=" * 50)
    
    # 创建测试数据
    image = torch.rand(1, 1024, 768, 3)
    mask = torch.rand(1024, 768)
    
    node = ResizeImageMask()
    
    resize_modes = ["stretch", "fill_crop", "fit_contain", "fit_fill"]
    interpolations = ["lanczos", "bilinear", "bicubic", "nearest"]
    
    for mode in resize_modes:
        print(f"\n测试模式：{mode}")
        for interp in interpolations:
            try:
                out_img, out_mask = node.resize(
                    image=image,
                    mask=mask,
                    width=512,
                    height=512,
                    resize_mode=mode,
                    interpolation=interp
                )
                print(f"  ✓ {interp}: {out_img.shape}")
            except Exception as e:
                print(f"  ✗ {interp}: {str(e)}")

if __name__ == "__main__":
    # 运行基本测试
    success = test_resize()
    
    if success:
        # 运行完整测试
        test_all_modes()
    
    print("\n" + "=" * 50)
    print("测试完成！")
    print("=" * 50)
