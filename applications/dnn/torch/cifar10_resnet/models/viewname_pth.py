import torch
import os

def check_pytorch_weights(file_path):
    """
    載入 .pth 檔案並列出所有層的名稱及其權重形狀。
    
    Args:
        file_path (str): .pth 檔案的完整路徑。
    """
    
    print(f"嘗試載入檔案: {file_path}")
    
    # 檢查檔案是否存在
    if not os.path.exists(file_path):
        print(f"錯誤: 檔案不存在於路徑 {file_path}")
        return

    try:
        # 載入檔案。使用 map_location='cpu' 確保即使在沒有 GPU 的環境下也能載入。
        checkpoint = torch.load(file_path, map_location=torch.device('cpu'))

        # --- 確定狀態字典的位置 ---
        
        # 判斷載入內容是否為狀態字典
        # 狀態字典通常是一個 dict，且其鍵值都是張量 (Tensor)
        if isinstance(checkpoint, dict):
            # 檢查常見的狀態字典鍵名 (如 'state_dict', 'model_state_dict')
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                print("\n✅ 載入成功! 這是包含在 'model_state_dict' 鍵下的完整檢查點。")
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                print("\n✅ 載入成功! 這是包含在 'state_dict' 鍵下的完整檢查點。")
            elif all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
                # 如果字典中所有值都是 Tensor，則它很可能就是狀態字典本身
                state_dict = checkpoint
                print("\n✅ 載入成功! 檔案直接就是模型的狀態字典 (State Dict)。")
            else:
                # 載入內容是字典，但不是標準的狀態字典格式
                print("\n⚠️ 載入內容是字典，但似乎不是標準的狀態字典格式。")
                print("--- 字典的頂級 Keys 如下: ---")
                print(list(checkpoint.keys()))
                return
        else:
            print(f"\n❌ 載入失敗! 檔案的內容類型不是字典 (而是 {type(checkpoint)})，無法解析。")
            return

        # --- 輸出層名稱和權重形狀 ---
        
        print("\n==============================================")
        print(f"模型權重資訊 (共 {len(state_dict)} 層):")
        print("==============================================")
        
        # 列出所有層的名稱和權重的形狀
        for name, param in state_dict.items():
            # name 是層的名稱 (Key)，param 是權重張量 (Value)
            print(f"層名稱 (Key): {name}")
            print(f"   權重形狀 (Shape): {tuple(param.shape)}")
            # 您也可以選擇查看資料類型，例如：
            # print(f"   資料類型 (Dtype): {param.dtype}")

        print("==============================================")

    except Exception as e:
        print(f"\n❌ 處理檔案時發生錯誤: {e}")
        print("這可能表示檔案已損壞，或它不是標準的 PyTorch .pth 格式。")

# ----------------------------------------------------
# 主要執行區塊
# ----------------------------------------------------

# ⚠️ 請將這裡的路徑替換為您檔案在電腦上的**絕對路徑**或**相對路徑**
file_path_to_check = 'best_subnet_macs60_mem250.pth' 

check_pytorch_weights(file_path_to_check)