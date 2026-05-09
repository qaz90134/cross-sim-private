
# ==========================================================
# 這是由演化搜尋自動生成的最佳子網路架構文件
# Best Config:  PeakMem <= 250KB
# ==========================================================
import torch
import os
from mcunet.tinynas.elastic_nn.networks.ofa_mcunets import OFAMCUNets

# ----------------------------------------------------------
# 1. 模型架構配置字典 (CFG)
# 這是演化搜尋找到的 "基因"
# ----------------------------------------------------------
BEST_CFG = \
{'d': [2, 1, 1, 1, 1, 2],
 'e': [4, 4, 3, 6, 4, 4, 3, 3, 4, 6, 4, 6, 4, 4, 6, 4, 4, 3, 4, 4],
 'image_size': 160,
 'ks': [5, 3, 5, 5, 7, 5, 3, 5, 5, 5, 7, 5, 7, 5, 7, 3, 3, 5, 3, 3],
 'wid': 0}


# ----------------------------------------------------------
# 2. 建構和載入模型的函數
# ----------------------------------------------------------
def build_best_subnet(pth_path='best_subnet_macs60_mem250.pth'):
    # 超級網路的預設參數 
    ofa_config = {
        'n_classes': 2,
        'bn_param': (0.1, 1e-3),
        'dropout_rate': 0.0,
        'base_stage_width': "mcunet384",
        'width_mult_list': [0.5, 0.75, 1.0],
        'ks_list': [3, 5, 7],
        'expand_ratio_list': [3, 4, 6],
        'depth_list': [0, 1, 2],
        'base_depth': [1, 2, 2, 2, 2],
        'fuse_blk1': True,
        'se_stages': [False, [False, True, True, True], True, True, True, False],
    }

    print("Building OFAMCUNet skeleton...")
    ofa_network = OFAMCUNets(**ofa_config)

    # 提取特定子網路
    ofa_network.set_active_subnet(**BEST_CFG)
    # 建立一個 MCUNets 模型
    subnet = ofa_network.get_active_subnet()

    # 載入權重
    if os.path.exists(pth_path):
        print(f"Loading weights from {pth_path}...")
        subnet.load_state_dict(torch.load(pth_path, map_location="cpu"))
    else:
        print(f"Warning: Weights file {pth_path} not found.")

    return subnet

if __name__ == '__main__':
    # 在腳本運行時測試模型建構
    model = build_best_subnet()
    print(f"Model built successfully. Image size: {BEST_CFG['image_size']}")
