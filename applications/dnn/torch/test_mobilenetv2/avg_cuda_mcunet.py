import sys
import os
import random
from pathlib import Path

current_file = Path(__file__).resolve()
root_dir = current_file.parents[4]
sys.path.append(str(root_dir))

import json
import torch
import torch.nn as nn
import numpy as np
from torchvision import datasets, transforms
from tqdm import tqdm

# --- MCUNet ---
from mcunet.tinynas.elastic_nn.networks.ofa_mcunets import OFAMCUNets
from mcunet.utils import AverageMeter, accuracy

# --- CrossSim ---
from simulator import CrossSimParameters
from simulator.algorithms.dnn.torch.convert import from_torch, synchronize
from simulator.algorithms.dnn.torch.profile import get_profiled_adc_inputs

MODEL_CONFIG_PATH = "mcunet_mac300m_mem256kb_acc92.0.json"
MODEL_WEIGHT_PATH = "mcunet_mac300m_mem256kb_acc92.0.pth"
# best_subnet_macs60_mem250.pth
# model_int8.pth
# model_w8a8_qat_best.pth
# model_w8a8_qat_best_20.pth
DATA_DIR = str(root_dir / "applications" / "dnn" / "data" / "datasets" / "vww" / "val")
BATCH_SIZE = 16
NUM_WORKERS = 0        
DEVICE = "cuda"         
NUM_RUNS = 10

SIMULATE_ANALOG = True       
ADC_BITS = 8                 
CELL_BITS = 8                
USE_CALIBRATION = False       
# ==========================================

def setup_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def build_val_loader(data_dir, resolution, batch_size, workers):
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset path not found: {data_dir}")

    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    
    val_transform = transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        normalize,
    ])

    val_dataset = datasets.ImageFolder(data_dir, transform=val_transform)
    
    print(f"[DataLoader] Found {len(val_dataset)} images.")
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=True, 
        num_workers=workers,
        pin_memory=False 
    )
    return val_loader

def calibrate_adc(analog_model, loader, device, num_batches=5):
    print(f"\n[Calibration] Running calibration on {num_batches} batches...")
    
    analog_model.eval()
    
    
    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            if i >= num_batches: break
            images = images.to(device)
            analog_model(images)
            
    adc_inputs = get_profiled_adc_inputs(analog_model)
    calibrated_ranges = [] 
    
    print("[Calibration] Analyzing profiled data...")
    for layer_idx, layer_data in enumerate(adc_inputs):
        if layer_data is None:
            calibrated_ranges.append(None)
            continue
            
        abs_data = np.abs(layer_data)
        
        suggested_max = np.percentile(abs_data, 99.99)
        calibrated_ranges.append([-suggested_max, suggested_max])
        print(f"  Layer {layer_idx}: Range +/- {suggested_max:.4f}")

    
    idx = 0
    for layer in analog_model.modules():
        if hasattr(layer, "core"):
            if idx < len(calibrated_ranges) and calibrated_ranges[idx] is not None:
                
                layer.core.params.xbar.adc.mvm.adc_range_option = \
                    layer.core.params.xbar.adc.mvm.adc_range_option.CALIBRATED
                layer.core.params.xbar.adc.mvm.calibrated_range = calibrated_ranges[idx]
                
                
                layer.core.params.xbar.adc.vmm.adc_range_option = \
                    layer.core.params.xbar.adc.vmm.adc_range_option.CALIBRATED
                layer.core.params.xbar.adc.vmm.calibrated_range = calibrated_ranges[idx]
            
            
            if hasattr(layer.core, 'params'):
                layer.core.params.simulation.analytics.profile_adc_inputs = False
            idx += 1
        
    print("[Calibration] Done. Ranges applied.\n")

def validate(model, loader, device):
    model.eval()
    model.to(device)
    top1 = AverageMeter()
    
    with torch.no_grad():
        with tqdm(total=len(loader), desc="Evaluating") as t:
            for images, targets in loader:
                images = images.to(device)
                targets = targets.to(device)

                outputs = model(images)
                acc1 = accuracy(outputs, targets, topk=(1,))[0]
                
                top1.update(acc1.item(), images.size(0))
                t.set_postfix({"Top1 Acc": f"{top1.avg:.2f}%"})
                t.update(1)
                
    return top1.avg

def main():
    
    setup_seed(42)

    if not os.path.exists(MODEL_CONFIG_PATH) or not os.path.exists(MODEL_WEIGHT_PATH):
        print("Error: Config or Weight file not found.")
        return

    
    print(f"Loading config from {MODEL_CONFIG_PATH}...")
    with open(MODEL_CONFIG_PATH, "r") as f:
        config = json.load(f)
    
    print("Initializing Digital Model...")
    ofa_network = OFAMCUNets(
        n_classes=2, bn_param=(0.1, 1e-3), dropout_rate=0.0,
        base_stage_width="mcunet384", width_mult_list=[0.5, 0.75, 1.0], 
        ks_list=[3, 5, 7], expand_ratio_list=[3, 4, 6], depth_list=[0, 1, 2],
        base_depth=[1, 2, 2, 2, 2], fuse_blk1=True, 
        se_stages=[False, [False, True, True, True], True, True, True, False],
    )
    ofa_network.set_active_subnet(**config)
    subnet = ofa_network.get_active_subnet()
    
    print(f"Loading weights...")
    state_dict = torch.load(MODEL_WEIGHT_PATH, map_location="cpu")
    subnet.load_state_dict(state_dict)

    
    if SIMULATE_ANALOG:
        print("\n[CrossSim] Converting to Analog Model ")
        
        
        params = CrossSimParameters()
        
        
        json_path = "my_config_cuda.json"
        if os.path.exists(json_path):
            # 把 try...except 拿掉，如果有錯就讓它直接停下來報錯
            params = params.from_json(json_path)
            print(f"[Config] Loaded from {json_path}")
        else:
            print(f"⚠️ [Warning] 找不到設定檔 {json_path}，將使用系統預設參數！")
        
        # params.xbar.device.cell_bits = CELL_BITS
        params.xbar.adc.mvm.bits = ADC_BITS

        
        if USE_CALIBRATION:
            params.simulation.analytics.profile_adc_inputs = True
            
            required_ntest = BATCH_SIZE * 10
            if params.simulation.analytics.ntest < required_ntest:
                 params.simulation.analytics.ntest = required_ntest
        else:
            params.xbar.adc.mvm.adc_range_option = \
                params.xbar.adc.mvm.adc_range_option.MAX

        
        subnet.to(DEVICE)
        analog_model = from_torch(subnet, params)
        model_to_run = analog_model
        
        print(f"  > Weight Bits: {params.xbar.device.cell_bits}")
        print(f"  > ADC Bits:    {params.xbar.adc.mvm.bits}")
        print(f"  > Calibration: {USE_CALIBRATION}")

    else:
        subnet.to(DEVICE)
        model_to_run = subnet

    
    resolution = config.get("image_size", 160)
    print(f"Building DataLoader (Resolution: {resolution})...")
    val_loader = build_val_loader(DATA_DIR, resolution, BATCH_SIZE, NUM_WORKERS)



    print(params)



    
    if SIMULATE_ANALOG and USE_CALIBRATION:
        calibrate_adc(model_to_run, val_loader, DEVICE)

    
    print(f"\nStarting Final Evaluation ({NUM_RUNS} runs)...")
    
    acc_list = []
    
    for run_idx in range(NUM_RUNS):
        print(f"\n" + "-"*30)
        print(f"👉 執行推論回合: {run_idx + 1} / {NUM_RUNS}")
        print("-" * 30)
        
        # ⚠️ 【關鍵】：如果開啟類比模擬，必須呼叫 synchronize
        # 這會強迫虛擬晶片「重新燒錄權重」，讓每一次推論的寫入誤差 (Programming Error) 都能重新隨機抽樣。
        # 否則你只是拿同一顆寫壞的晶片跑 10 次而已。
        if SIMULATE_ANALOG:
            synchronize(model_to_run)
            
        # 執行推論
        acc = validate(model_to_run, val_loader, DEVICE)
        acc_list.append(acc)
        print(f"\n[Run {run_idx + 1}] Top-1 Accuracy: {acc:.2f}%")

    # 計算平均值與標準差
    avg_acc = np.mean(acc_list)
    std_acc = np.std(acc_list)

    print("\n" + "="*50)
    print(f" 📊 [統計結果] 類比推論 (Analog Inference)")
    print("="*50)
    print(f" - 硬體模式 (Device) : {DEVICE}")
    print(f" - 總推論次數 (Runs) : {NUM_RUNS} 次")
    print(f" - 每次準確率清單   : {[round(a, 2) for a in acc_list]}")
    print(f" - ⭐ 平均準確率 (Avg): {avg_acc:.2f}%")
    print(f" - 📈 標準差 (Std)   : {std_acc:.2f}%")
    print("="*50)

# # === 智慧搜尋第一層類比卷積 ===
#     print("\n[Debug] 正在提取實體晶片權重...")
#     for name, module in analog_model.named_modules():
#         if hasattr(module, 'get_core_weights'):
#             noisy_weights = module.get_core_weights()
#             print(f"👉 成功抓取類比層: {name}")
            
#             # 安全轉換：處理可能在 GPU 上的 CuPy 或 PyTorch 張量
#             # 安全轉換：處理可能在 GPU 上的 CuPy 或 PyTorch 張量
#             # === 安全轉換與剝除外衣 ===
#             # 如果回傳的是 List 或 Tuple (例如包含 [weights, biases])，我們只取第一個(權重)
#             if isinstance(noisy_weights, (list, tuple)):
#                 noisy_weights = noisy_weights[0]

#             # 剝開之後，再來做安全轉換
#             if isinstance(noisy_weights, torch.Tensor):
#                 weights_to_print = noisy_weights.detach().cpu().numpy()
#             elif hasattr(noisy_weights, 'get'):
#                 weights_to_print = noisy_weights.get()
#             else:
#                 weights_to_print = np.array(noisy_weights)
                
#             print(f"權重形狀: {weights_to_print.shape}")
#             print("這就是存在虛擬晶片上的真實(充滿雜訊的)權重 (Channel 0, Filter 0)：\n", weights_to_print[0, 0, :, :])
#             break  # 找到第一層就停下來，不要全部印出來洗版
#     # ==========================================


if __name__ == "__main__":
    main()