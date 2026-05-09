import numpy as np
from .iadc import IADC
from simulator.backend import ComputeBackend

xp = ComputeBackend()

class LoadingADC(IADC):
    """
    LoadingADC:
    模擬 Bit Line Loading 效應與狀態相依雜訊 (State-Dependent Noise)。
    
    """

    def set_limits(self, matrix):
        super().set_limits(matrix)

    def convert(self, vector):
        
        if hasattr(vector, 'abs'):
            vec_abs = vector.abs()
            vec_mean = float(vec_abs.mean())
        else:
            vec_abs = np.abs(vector)
            vec_mean = float(np.mean(vec_abs))

        is_nA = vec_mean > 500.0
        x_ideal_uA = vector / 1000.0 if is_nA else vector 

        
        
        
        x_abs_uA = xp.abs(x_ideal_uA)
        x_sign = xp.sign(x_ideal_uA) 

        
        y_reduced_abs_uA = -0.0051 * (x_abs_uA ** 2) + 0.9617 * x_abs_uA + 0.1091
        
        
        sigma_uA = 0.0032 * (y_reduced_abs_uA ** 2) - 0.0269 * y_reduced_abs_uA + 0.116
        sigma_uA = xp.maximum(sigma_uA, 0.0)

        
        noise_uA = xp.random.normal(loc=0.0, scale=sigma_uA, size=vector.shape).astype(vector.dtype)
        y_noisy_abs_uA = y_reduced_abs_uA + noise_uA

        
        y_noisy_uA = y_noisy_abs_uA * x_sign

        
        I_final = y_noisy_uA * 1000.0 if is_nA else y_noisy_uA

        
        
        
        if self.bits is None or self.bits == 0:
            return I_final

        input_clipped = I_final.clip(self.min, self.max)
        n_levels = 2 ** self.bits
        
        if self.max == self.min:
            return input_clipped

        s = (input_clipped - self.min) / (self.max - self.min)
        q = xp.round(s * (n_levels - 1))
        output = q * (self.max - self.min) / (n_levels - 1) + self.min

        return output
