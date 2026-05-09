#
# Copyright 2017-2023 Sandia Corporation. Under the terms of Contract DE-AC04-94AL85000 with
# Sandia Corporation, the U.S. Government retains certain rights in this software.
#
# See LICENSE for full license details
#
# 通用裝置模型 (Generic device models) 實作了可參數化的裝置模型，它們不代表任何特定的實體裝置，可以用來對裝置的精準度進行掃描分析。這些模型的名稱形式為 (X)(Y)Device，並在 generic_error.py 中實作。

# (X) 可以是 Normal 或 Uniform，用來指定施加的隨機電導誤差是來自常態分佈還是均勻分佈。分佈的寬度由 params.xbar.device.programming_error.magnitude 或 params.xbar.device.read_noise.magnitude 參數控制。

# (Y) 可以是 Independent、Proportional 或 InverseProportional。第一個表示隨機誤差的大小與電導狀態無關；第二個表示誤差大小與電導狀態成正比；第三個則表示誤差大小與電阻狀態成正比
from .idevice import EmptyDevice
from abc import ABC, abstractmethod

from simulator.backend import ComputeBackend

xp = ComputeBackend()  # Represents either cupy or numpy

# 方法接收一個矩陣，並回傳一個形狀相同、填滿了隨機誤差值的矩陣
class AbstractError(ABC):
    """An interface for creating arrays of random values from a given distribution."""

    def __init__(self, magnitude):
        self.magnitude = magnitude

    @abstractmethod
    def create_error(self, matrix):
        """Create a random matrix by sampling from a distribution.

        Args:
            matrix (np.nd_matrix): The normalized conductance matrix from which the random matrix is created

        Returns:
            np.nd_matrix : A 2d array of random values with the same shape as the input matrix
        """
        pass

# 從均勻分佈 中抽樣，產生隨機誤差。產生的誤差值會被平移和縮放，使其中心為 0，寬度由 self.magnitude 參數控制
class UniformError(AbstractError):
    def create_error(self, matrix):
        """Create a random matrix by sampling from a uniform distribution."""
        distribution = xp.random.uniform(size=matrix.shape)
        shifted_and_scaled_distribution = (distribution - 0.5) * self.magnitude
        return shifted_and_scaled_distribution

# 從 高斯分佈，中抽樣產生隨機誤差。分佈的標準差 (sigma) 由 self.magnitude 參數控制
class NormalError(AbstractError):
    def create_error(self, matrix, sigma: float | int = None):
        """Create an array of random values sampled from a normal distribution.

        Args:
            sigma (float, optional): std of error to apply to normalized conductances. Defaults to None.
        """
        sigma = sigma if sigma is not None else self.magnitude
        Rall = xp.random.normal(scale=sigma, size=matrix.shape)
        return Rall

# 接收原始的電導矩陣和隨機誤差矩陣，並回傳施加誤差後的新電導矩陣
class AbstractScalar(ABC):
    @abstractmethod
    def scale_and_add(self, random_matrix, input_matrix):
        """Scale the input random_matrix.

        Args:
            input_matrix (_type_): 2d matrix of normalized conductances
            random_matrix (_type_): normalized conductances with random errors applied, same shape as input_matrix
        """
        raise NotImplementedError

# 將誤差矩陣加到原始電導矩陣
class Independent(AbstractScalar):
    """Apply an error that is conductance invariant."""

    def scale_and_add(self, random_matrix, input_matrix):
        return input_matrix + random_matrix

# 將誤差矩陣加到原始電導矩陣 有乘上比例
class Proportional(AbstractScalar):
    """Apply an error that scales proportionally with conductance."""

    def scale_and_add(self, random_matrix, input_matrix):
        return input_matrix * (1 + random_matrix)

# 將誤差矩陣加到原始電導矩陣 有乘上比例越大電導越小
class Inverse(AbstractScalar):
    """Apply an error that scales inversely with conductance
    If conductance is zero, no error is applied.
    """

    def scale_and_add(self, random_matrix, input_matrix):
        signs = xp.backend.sign(input_matrix)
        magnitudes = xp.backend.abs(input_matrix)

        def inverse_func(x):
            return 1 / x if x > 0 else 0

        scaled_magnitudes = xp.backend.vectorize(inverse_func)(magnitudes)
        scaled_random_matrix = random_matrix * scaled_magnitudes * signs
        return input_matrix + scaled_random_matrix


class GenericDevice(EmptyDevice):
    """Abstract base class for composed devices.

    Attributes:
        distribution_type (AbstractError) : A class which generates the random
            matrices based on the shape of the input matrix.
        scalar_type (AbstractScalar) : The class which scales the random matrix
    """

    distribution_type: AbstractError
    scalar_type: AbstractScalar

    def __init__(self, device_params, weight_error_params):
        super().__init__(device_params, weight_error_params)
        self.distribution = self.distribution_type(self.magnitude)
        self.scalar = self.scalar_type()

    def _apply_error(self, matrix):
        error = self.distribution.create_error(matrix)
        return self.scalar.scale_and_add(error, matrix)

    def read_noise(self, input_):
        return self._apply_error(input_)

    def programming_error(self, input_):
        return self._apply_error(input_)


class NormalIndependentDevice(GenericDevice):
    distribution_type = NormalError
    scalar_type = Independent


class NormalProportionalDevice(GenericDevice):
    distribution_type = NormalError
    scalar_type = Proportional


class NormalInverseProportionalDevice(GenericDevice):
    distribution_type = NormalError
    scalar_type = Inverse


class UniformIndependentDevice(GenericDevice):
    distribution_type = UniformError
    scalar_type = Independent


class UniformProportionalDevice(GenericDevice):
    distribution_type = UniformError
    scalar_type = Proportional


class UniformInverseProportionalDevice(GenericDevice):
    distribution_type = UniformError
    scalar_type = Inverse
