from ..idevice import EmptyDevice
from ...backend import ComputeBackend
import numpy as np

xp = ComputeBackend()

class FLASH(EmptyDevice):
    """
    自定義的 NOR Flash 模型。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        
        
        self.Gmin = 1 / self.device_params.Rmax
        self.Gmax = 1 / self.device_params.Rmin
        
        
        
        self.Imax = self.Gmax * self.device_params.Vread * 1e9  
        
        
        if self.on_off_ratio == 0:
            self.Imin = 0
        else:
            self.Imin = self.Imax / self.on_off_ratio

        
        self.lut_x = np.linspace(0.0, 1.0, 2048)
        
        
        I_range_nA = self.Imax - self.Imin
        I_uA = (self.Imin + self.lut_x * I_range_nA) / 1000.0
        
        term1 = -0.01278 + 0.01966 * I_uA
        term2 = 0.9307 + 0.0002 * np.power(np.maximum(I_uA, 0), 2.9070)
        sigma_uA = np.maximum(term1 * term2, 0.0)
        
        self.lut_y = sigma_uA * (1000.0 / I_range_nA)
        
        
        self.lut_x = xp.asarray(self.lut_x)
        self.lut_y = xp.asarray(self.lut_y)


    def _calculate_current(self, input_):

        
        I = (
            self.Imin
            + (self.Imax - self.Imin) * (input_ - self.Gmin_norm) / self.Grange_norm
        )
        return I
    
        """
        params_list = [
    # {"gmax": 2.50e-08, "gmin": 4.40e-13, "alpha": 0.09552, "Iref":100e-9},
    # {"gmax": 3.75e-08, "gmin": 4.40e-13, "alpha": 0.09014, "Iref":150e-9},
    # {"gmax": 5.00e-08, "gmin": 4.40e-13, "alpha": 0.08506, "Iref":200e-9},
    # {"gmax": 6.25e-08, "gmin": 4.40e-13, "alpha": 0.08027, "Iref":250e-9},
    # {"gmax": 1.00e-07, "gmin": 4.40e-13, "alpha": 0.06746, "Iref":400e-9},
    # {"gmax": 1.13e-07, "gmin": 4.40e-13, "alpha": 0.06366, "Iref":450e-9},
    # {"gmax": 1.50e-07, "gmin": 4.40e-13, "alpha": 0.05350, "Iref":600e-9},
    # {"gmax": 1.63e-07, "gmin": 4.40e-13, "alpha": 0.05049, "Iref":650e-9},
    {"gmax": 2.00e-07, "gmin": 4.40e-13, "alpha": 0.04243, "Iref":800e-9},
    # {"gmax": 2.13e-07, "gmin": 4.40e-13, "alpha": 0.04004, "Iref":850e-9},
]

        """
    def programming_error(self, input_):

        
        # ==========================================
        ENABLE_PROG_NOISE = False   
        # ==========================================

        
        if ENABLE_PROG_NOISE:
            
            params_list = [
                {"gmax": 2.50e-08, "gmin": 4.40e-13, "alpha": 0.09552, "Iref": 100e-9},
                {"gmax": 3.75e-08, "gmin": 4.40e-13, "alpha": 0.09014, "Iref": 150e-9},
                {"gmax": 5.00e-08, "gmin": 4.40e-13, "alpha": 0.08506, "Iref": 200e-9},
                {"gmax": 6.25e-08, "gmin": 4.40e-13, "alpha": 0.08027, "Iref": 250e-9},
                {"gmax": 1.00e-07, "gmin": 4.40e-13, "alpha": 0.06746, "Iref": 400e-9},
                {"gmax": 1.13e-07, "gmin": 4.40e-13, "alpha": 0.06366, "Iref": 450e-9},
                {"gmax": 1.50e-07, "gmin": 4.40e-13, "alpha": 0.05350, "Iref": 600e-9},
                {"gmax": 1.63e-07, "gmin": 4.40e-13, "alpha": 0.05049, "Iref": 650e-9},
                {"gmax": 2.00e-07, "gmin": 4.40e-13, "alpha": 0.04243, "Iref": 800e-9},
                {"gmax": 2.13e-07, "gmin": 4.40e-13, "alpha": 0.04004, "Iref": 850e-9},
            ]

            current_rmin = getattr(self, 'Rmin', 1.0 / 2.00e-07)
            current_rmax = getattr(self, 'Rmax', 1.0 / 4.40e-13)
            current_gmax = 1.0 / current_rmin
            current_gmin = 1.0 / current_rmax

            best_match = min(params_list, key=lambda p: abs(p["gmax"] - current_gmax))
            s_gmax = best_match["gmax"]
            s_gmin = best_match["gmin"]
            s_alpha = best_match["alpha"]

            if not hasattr(type(self), '_has_printed_prog_error_params'):
                print("\n" + "="*55)
                type(self)._has_printed_prog_error_params = True

            
            G_target = s_gmin + input_ * (s_gmax - s_gmin)
            sigma = s_alpha * G_target
            physical_noise = xp.random.normal(loc=0.0, scale=sigma, size=input_.shape).astype(input_.dtype)
            normalized_noise = physical_noise / s_gmax
            delta_W = ((normalized_noise * s_gmax) / (s_gmax - s_gmin))
            
            
            input_ = input_ + delta_W

            
            if not hasattr(type(self), '_has_printed_delta_w_stats') and input_.size > 1000:
                import math
                mean_abs_w = float(xp.mean(xp.abs(input_)))      
                rms_w = float(xp.sqrt(xp.mean(input_**2)))       
                mean_abs_dw = float(xp.mean(xp.abs(delta_W)))    
                rms_dw = float(xp.sqrt(xp.mean(delta_W**2)))     
                
                ratio_abs = (mean_abs_dw / (mean_abs_w + 1e-9)) * 100
                ratio_rms = (rms_dw / (rms_w + 1e-9)) * 100
                snr_db = 20 * math.log10((rms_w + 1e-9) / (rms_dw + 1e-9))
                
                type(self)._has_printed_delta_w_stats = True

        else:
            
            if not hasattr(type(self), '_has_printed_prog_noise_off') and input_.ndim >= 2:
                print("\n" + ""*20)
        
                print(""*20 + "\n")
                type(self)._has_printed_prog_noise_off = True

        input_ = self.apply_ir_drop(input_)

        
        
        
        input_ = input_.clip(0.0, 1.0)
        
        return input_



    def read_noise(self, input_):
        """
        Read / Readout Noise Model
        """
        
        occurrence_rate = 0.01            
        noise_mag_nA = 195.6              
        noise_mag_A = noise_mag_nA * 1e-9 
        v_read = getattr(self, 'Vread', 0.1) 

        
        current_rmin = getattr(self, 'Rmin', 1.0 / 2.00e-07)
        current_rmax = getattr(self, 'Rmax', 1.0 / 4.40e-13)
        
        s_gmax = 1.0 / current_rmin
        s_gmin = 1.0 / current_rmax
        print(f".", end="", flush=True)
        
         
        
        mask = (xp.random.rand(*input_.shape) < occurrence_rate).astype(input_.dtype)
        print(f".", end="", flush=True)
        
        delta_g_mag = noise_mag_A / v_read

        
        delta_w_mag = delta_g_mag / (s_gmax - s_gmin)

        signs = xp.where(xp.random.rand(*input_.shape) > 0.5, 1.0, -1.0).astype(input_.dtype)
        
        
        delta_W = mask * signs * delta_w_mag

        
        if not hasattr(type(self), '_has_printed_read_noise_stats') and input_.size > 1000:
            active_noise_count = int(xp.sum(mask))
            actual_rate = (active_noise_count / input_.size) * 100
            type(self)._has_printed_read_noise_stats = True

        
     
        input_ = input_ + delta_W
        input_ = input_.clip(0.0, 1.0)

        return input_
    
    def drift_error(self, input_, time):
        """
        Time & State-Dependent Drift Error Model
        """
        
        
        
        
        v_read = getattr(self, 'read_voltage', 0.1)
        current_rmax = getattr(self, 'Rmax', 1.0 / 4.40e-13)
        s_gmin = 1.0 / current_rmax

        
        
        
        
        Ion_t0 = 1563.483278
        sigma_I_t0 = 56.37885335
        
        
        Ion_t1 = 1573.564577
        sigma_I_t1 = 87.37493076

        
        Ion_t = Ion_t0 + (Ion_t1 - Ion_t0) * time
        sigma_I_t = sigma_I_t0 + (sigma_I_t1 - sigma_I_t0) * time

        s_alpha = sigma_I_t / Ion_t

        
        s_gmax = (Ion_t * 1e-9) / v_read

        G_target = s_gmin + input_ * (s_gmax - s_gmin)

        sigma_G = s_alpha * G_target

        physical_noise_G = xp.random.normal(
            loc=0.0, 
            scale=sigma_G, 
            size=input_.shape
        ).astype(input_.dtype)

        
        G_actual = G_target + physical_noise_G

        
        
        
        
        input_ = (G_actual - s_gmin) / (s_gmax - s_gmin)
        
        
        input_ = input_.clip(0.0, 1.0)

        
        
        
        if not hasattr(type(self), '_has_printed_drift_conversion_stats') and input_.size > 1000:
            type(self)._has_printed_drift_conversion_stats = True

        return input_
    


    def apply_ir_drop(self, input_):
        """
        """
    
        ENABLE_IR_DROP = True        

        RBLwire  = 0.3               
        RSLwire  = 0.3               
        Rrouting = 15.0              
        Iref     = 150e-9            
        
        if not ENABLE_IR_DROP or input_.ndim < 2:
            return input_
            
        
        num_rows, num_cols = input_.shape
        
        
        r_idx = xp.arange(num_rows, dtype=input_.dtype).reshape(-1, 1)
        c_idx = xp.arange(num_cols, dtype=input_.dtype).reshape(1, -1)

        
        R_accum = Rrouting + (r_idx * RBLwire + c_idx * RSLwire)
        V_drop = Iref * c_idx * R_accum
        ir_drop_matrix = xp.exp(-14.75 * V_drop)
        
        if not hasattr(type(self), '_has_printed_ir_drop_stats') and input_.size > 1000:
            type(self)._has_printed_ir_drop_stats = True

        
        output_ = input_ * ir_drop_matrix

        return output_
