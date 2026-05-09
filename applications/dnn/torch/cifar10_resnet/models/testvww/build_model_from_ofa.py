import torch
import os
import sys

# 嘗試導入 OFAMCUNets
# 假設此腳本位於專案根目錄，或者您已將專案路徑加入 PYTHONPATH
try:
    from mcunet.tinynas.elastic_nn.networks.ofa_mcunets import OFAMCUNets
except ImportError:
    print("錯誤：找不到 mcunet 模組。")
    print("請將此檔案放在 'mcunetv2-dev-main' 資料夾的根目錄下執行。")
    sys.exit(1)

# ==============================================================================
# 1. 最佳模型架構配置 (來自您的 NAS 搜尋結果)
# ==============================================================================
BEST_CFG = {
    'd': [1, 2, 2, 2, 1, 0],
    'e': [4, 3, 3, 4, 4, 3, 3, 6, 3, 3, 3, 6, 4, 4, 6, 4, 4, 3, 4, 3],
    'image_size': 160,
    'ks': [5, 3, 5, 3, 7, 3, 3, 5, 3, 5, 7, 5, 3, 5, 7, 3, 7, 5, 7, 5],
    'wid': 0  # 0.5x
}

# ==============================================================================
# 2. 模型建構函數
# ==============================================================================
def build_mcunet_model(weights_path=None):
    """
    使用 OFAMCUNets 類別重建最佳子網路。
    """
    # 這些參數必須與您訓練 OFA 超級網路時使用的參數完全一致
    # 通常 Lab3 的預設參數如下：
    ofa_config = {
        'n_classes': 2,  # VWW 任務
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

    print("正在初始化 OFA 超級網路骨架...")
    ofa_network = OFAMCUNets(**ofa_config)

    print(f"正在提取子網路 (Image Size: {BEST_CFG['image_size']})...")
    # 這一步會根據 BEST_CFG 設定 "active" 的子網路配置
    ofa_network.set_active_subnet(**BEST_CFG)
    
    # get_active_subnet() 會返回一個乾淨的、獨立的 PyTorch 模型
    # 這個模型只包含被選中的層和權重
    subnet = ofa_network.get_active_subnet(preserve_weight=True)

    # 如果有提供權重檔路徑，則載入權重
    if weights_path:
        if os.path.exists(weights_path):
            print(f"正在載入權重: {weights_path} ...")
            state_dict = torch.load(weights_path, map_location='cpu')
            subnet.load_state_dict(state_dict)
            print("權重載入成功！")
        else:
            print(f"警告：找不到權重檔 {weights_path}，模型將使用隨機初始化權重。")

    return subnet

# ==============================================================================
# 3. 主程式測試
# ==============================================================================
if __name__ == "__main__":
    # 設定您的 .pth 檔案名稱 (如果有的話)
    pth_file = "best_subnet_macs60_mem250.pth"
    
    # 建立模型
    model = build_mcunet_model(weights_path=pth_file)
    model.eval()
    
    print("\n模型建立完成！")
    
    # 簡單的推論測試
    dummy_input = torch.randn(1, 3, 160, 160)
    output = model(dummy_input)
    
    print(f"推論測試輸出形狀: {output.shape}") # 預期 [1, 2]
    
    # 計算參數量
    params = sum(p.numel() for p in model.parameters())
    print(f"模型參數量: {params/1e6:.2f} M")