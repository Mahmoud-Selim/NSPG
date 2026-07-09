from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp


def mish(x):
    return x * jnp.tanh(nn.softplus(x))


class ResBlock(nn.Module):
    features: int

    @nn.compact
    def __call__(self, x):
        residual = x
        x = nn.relu(x)
        x = nn.Conv(self.features, kernel_size=(3, 3), strides=(1, 1), padding="SAME")(x)
        x = nn.relu(x)
        x = nn.Conv(self.features, kernel_size=(3, 3), strides=(1, 1), padding="SAME")(x)
        return x + residual


class ImpalaBlock(nn.Module):
    features: int

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(self.features, kernel_size=(3, 3), strides=(1, 1), padding="SAME")(x)
        x = nn.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding="SAME")
        x = ResBlock(self.features)(x)
        x = ResBlock(self.features)(x)
        return x


# class ImpalaSmallEncoder(nn.Module):
#     """
#     Simple IMPALA-style encoder for image observations.
#     Assumes NHWC input.
#     """
#     latent_dim: int = 256

#     @nn.compact
#     def __call__(self, obs: jnp.ndarray):
#         x = obs.astype(jnp.float32)

#         # normalize uint8 images if needed
#         if x.dtype == jnp.uint8:
#             x = x / 255.0
#         else:
#             # robust fallback for float images in [0,255]
#             x = x / 255.0 if x.max() > 1.0 else x

#         x = ImpalaBlock(16)(x)
#         x = ImpalaBlock(32)(x)
#         x = ImpalaBlock(32)(x)

#         x = nn.relu(x)
#         x = x.reshape((x.shape[0], -1))
#         x = nn.Dense(self.latent_dim)(x)
#         x = nn.relu(x)
#         return x
    
class ImpalaSmallEncoder(nn.Module):
    latent_dim: int = 256

    @nn.compact
    def __call__(self, obs: jnp.ndarray):
        x = obs.astype(jnp.float32) / 255.0

        x = ImpalaBlock(16)(x)
        x = ImpalaBlock(32)(x)
        x = ImpalaBlock(32)(x)

        x = nn.relu(x)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(self.latent_dim)(x)
        x = nn.relu(x)
        return x


encoder_modules = {
    "impala_small": ImpalaSmallEncoder,
}
