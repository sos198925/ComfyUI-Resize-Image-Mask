# 导入 Resize 节点类
from .nodes import ResizeImageMask

# 定义节点映射字典，用于 ComfyUI 识别和加载节点
NODE_CLASS_MAPPINGS = {
    "ResizeImageMask": ResizeImageMask,  # 节点的唯一标识符
}

# 定义节点显示名称映射，用于在界面上显示更友好的名称
NODE_DISPLAY_NAME_MAPPINGS = {
    "ResizeImageMask": "Resize (图像蒙版同步调整)",  # 在节点列表中显示的名称
}
