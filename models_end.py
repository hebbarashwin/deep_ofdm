import tensorflow as tf
from tensorflow.keras.layers import Layer, Conv2D, SeparableConv2D, BatchNormalization
from tensorflow.keras.activations import relu
from sionna.utils import log10, insert_dims
import numpy as np

###############################################################################
# ResidualBlock with Projection Skip
###############################################################################
class ResidualBlock(Layer):
    r"""
    This Keras layer implements a residual block:
       BN -> ReLU -> SeparableConv2D -> BN -> ReLU -> SeparableConv2D
    plus a skip connection.

    It supports an optional 1x1 projection on the skip path if the input
    channels differ from the output channels.

    Parameters:
      in_channels: Number of channels in the input tensor.
      out_channels: Number of channels produced by this block.
      kernel_size: Kernel size for the SeparableConv2D layers.
      dilation_rate: Dilation rate for the SeparableConv2D layers.

    Input shape:  [batch, H, W, in_channels]
    Output shape: [batch, H, W, out_channels]
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=(3,3),
                 dilation_rate=(1,1),
                 **kwargs):
        super().__init__(**kwargs)
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._dilation_rate = dilation_rate

    def build(self, input_shape):
        # First BN -> ReLU -> SeparableConv2D
        self._bn_1 = BatchNormalization()
        self._conv_1 = SeparableConv2D(filters=self._out_channels,
                                       kernel_size=self._kernel_size,
                                       dilation_rate=self._dilation_rate,
                                       padding='same',
                                       activation=None)
        # Second BN -> ReLU -> SeparableConv2D
        self._bn_2 = BatchNormalization()
        self._conv_2 = SeparableConv2D(filters=self._out_channels,
                                       kernel_size=self._kernel_size,
                                       dilation_rate=self._dilation_rate,
                                       padding='same',
                                       activation=None)
        # If input channels differ from output channels, project via 1x1 conv.
        if self._in_channels != self._out_channels:
            self._skip_conv = Conv2D(filters=self._out_channels,
                                     kernel_size=1,
                                     padding='same',
                                     use_bias=False)
        else:
            self._skip_conv = None

    def call(self, inputs):
        z = self._bn_1(inputs)
        z = relu(z)
        z = self._conv_1(z)

        z = self._bn_2(z)
        z = relu(z)
        z = self._conv_2(z)

        # Apply projection on the skip path if needed.
        if self._skip_conv is not None:
            inputs = self._skip_conv(inputs)
        return z + inputs

###############################################################################
# NeuralReceiver
###############################################################################
class NeuralReceiver(Layer):
    r"""
    A residual convolutional neural receiver.
      - An input Conv2D with self._num_conv_channels filters.
      - 5 ResidualBlocks, each operating at 2*self._num_conv_channels channels.
        (Kernel sizes & dilation rates are as defined by your table.)
      - An output Conv2D mapping to num_bits_per_symbol filters.

    Input:
      y : [batch, num_rx_antenna, num_ofdm_symbols, num_subcarriers], tf.complex
      no : [batch], tf.float32

    Output:
      [batch, num_ofdm_symbols, num_subcarriers, num_bits_per_symbol]
    """
    def __init__(self, num_conv_channels, num_bits_per_symbol, with_pilot_pattern = False, **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._num_bits_per_symbol = num_bits_per_symbol
        self.with_pilot_pattern = with_pilot_pattern

    def build(self, input_shape):
        # 1) Input conv: uses self._num_conv_channels filters.
        self._input_conv = Conv2D(filters=self._num_conv_channels,
                                  kernel_size=(3,3),
                                  dilation_rate=(1,1),
                                  padding='same',
                                  activation=None)
        # 2) Residual Blocks: each will output 2*self._num_conv_channels channels.
        # Block 1: projects from self._num_conv_channels to 2*self._num_conv_channels.
        self._res_block_1 = ResidualBlock(in_channels=self._num_conv_channels,
                                          out_channels=2*self._num_conv_channels,
                                          kernel_size=(7,5),
                                          dilation_rate=(7,2))
        # Blocks 2-5: maintain 2*self._num_conv_channels channels.
        self._res_block_2 = ResidualBlock(in_channels=2*self._num_conv_channels,
                                          out_channels=2*self._num_conv_channels,
                                          kernel_size=(7,5),
                                          dilation_rate=(7,1))
        self._res_block_3 = ResidualBlock(in_channels=2*self._num_conv_channels,
                                          out_channels=2*self._num_conv_channels,
                                          kernel_size=(5,3),
                                          dilation_rate=(1,2))
        self._res_block_4 = ResidualBlock(in_channels=2*self._num_conv_channels,
                                          out_channels=2*self._num_conv_channels,
                                          kernel_size=(5,3),
                                          dilation_rate=(1,2))
        self._res_block_5 = ResidualBlock(in_channels=2*self._num_conv_channels,
                                          out_channels=2*self._num_conv_channels,
                                          kernel_size=(3,3),
                                          dilation_rate=(1,1))
        # 3) Output conv: maps to num_bits_per_symbol filters.
        self._output_conv = Conv2D(filters=self._num_bits_per_symbol,
                                   kernel_size=(1,1),
                                   dilation_rate=(1,1),
                                   padding='same',
                                   activation=None)

    def call(self, inputs):
        if not self.with_pilot_pattern:
            y, no = inputs
            pilots = None
        else:
            y, no, pilots = inputs
            pilots = tf.transpose(pilots, [0,2,3,1])
        # Convert noise variance to log10 scale.
        no = log10(no)
        # Rearrange y from [batch, num_rx_ant, sym, subc] to [batch, sym, subc, num_rx_ant].
        y = tf.transpose(y, [0, 2, 3, 1])
        # Expand no to match spatial dimensions and tile.
        no = insert_dims(no, 3, 1)
        no = tf.tile(no, [1, tf.shape(y)[1], tf.shape(y)[2], 1])
        # Concatenate real and imaginary parts of y with noise.
        z = tf.concat([tf.math.real(y),
                       tf.math.imag(y),
                       no], axis=-1)
        if pilots is not None:
            z = tf.concat([z, tf.math.real(pilots), tf.math.imag(pilots)], axis=-1)
        # Pass through the input conv and the residual blocks.
        z = self._input_conv(z)                        # [batch, sym, subc, num_conv_channels]
        z = self._res_block_1(z)                         # -> [batch, sym, subc, 2*num_conv_channels]
        z = self._res_block_2(z)
        z = self._res_block_3(z)
        z = self._res_block_4(z)
        z = self._res_block_5(z)
        z = self._output_conv(z)                         # [batch, sym, subc, num_bits_per_symbol]
        return z


class NeuralPrecoderAblation(Layer):
    r"""
    A configurable neural precoder for ablation studies.
    
    This version allows you to control:
    - Number of residual blocks (depth)
    - Kernel sizes for different blocks
    - Dilation rates for different blocks
    - Channel widths
    
    The architecture follows the same pattern as the default NeuralPrecoder:
      1) Input Conv2D → 2) Initial ResidualBlock → 3) Projection Conv2D →
      4) N ResidualBlocks → 5) Output Conv2D → Skip connection → Energy norm

    Input:
      x : [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
    Output:
      [batch, 1, num_ofdm_symbols, num_subcarriers], tf.complex
    """
    def __init__(self, 
                 num_conv_channels=32, 
                 num_filters=1,
                 num_res_blocks=4,
                 res_kernel_size=(5, 5),  # Can be tuple or list of tuples
                 res_dilation=(1, 1),     # Can be tuple or list of tuples
                 initial_res_kernel=(7, 5),
                 initial_res_dilation=(7, 2),
                 **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._num_filters = num_filters
        self._num_res_blocks = num_res_blocks
        
        # Handle kernel sizes - can be single tuple or list of tuples
        if isinstance(res_kernel_size, int):
            res_kernel_size = (res_kernel_size, res_kernel_size)
        if isinstance(initial_res_kernel, int):
            initial_res_kernel = (initial_res_kernel, initial_res_kernel)
        if isinstance(initial_res_dilation, int):
            initial_res_dilation = (initial_res_dilation, initial_res_dilation)
        if isinstance(res_dilation, int):
            res_dilation = (res_dilation, res_dilation)

        if isinstance(res_kernel_size[0], int):
            # Single kernel size for all blocks
            self._res_kernel_sizes = [res_kernel_size] * num_res_blocks
        else:
            # List of kernel sizes
            self._res_kernel_sizes = list(res_kernel_size)
            if len(self._res_kernel_sizes) != num_res_blocks:
                raise ValueError(f"If providing list of kernel sizes, must have {num_res_blocks} elements")
        
        # Handle dilation rates - can be single tuple or list of tuples
        if isinstance(res_dilation[0], int):
            # Single dilation for all blocks
            self._res_dilations = [res_dilation] * num_res_blocks
        else:
            # List of dilations
            self._res_dilations = list(res_dilation)
            if len(self._res_dilations) != num_res_blocks:
                raise ValueError(f"If providing list of dilations, must have {num_res_blocks} elements")
        
        self._initial_res_kernel = initial_res_kernel
        self._initial_res_dilation = initial_res_dilation

    def build(self, input_shape):
        # Input convolution
        self._input_conv_x = Conv2D(
            filters=self._num_conv_channels,
            kernel_size=(3, 3), 
            padding='same', 
            activation=None
        )
        
        # Initial residual block (like original architecture)
        self._initial_res_block = ResidualBlock(
            in_channels=self._num_conv_channels,
            out_channels=2 * self._num_conv_channels,
            kernel_size=self._initial_res_kernel,
            dilation_rate=self._initial_res_dilation
        )
        
        # Projection convolution
        self._projection_conv = Conv2D(
            filters=2 * self._num_conv_channels,
            kernel_size=(1, 1), 
            padding='same', 
            activation=None
        )
        
        # Main residual blocks (configurable number)
        self._res_blocks = []
        for i in range(self._num_res_blocks):
            block = ResidualBlock(
                in_channels=2 * self._num_conv_channels,
                out_channels=2 * self._num_conv_channels,
                kernel_size=self._res_kernel_sizes[i],
                dilation_rate=self._res_dilations[i]
            )
            self._res_blocks.append(block)
        
        # Output convolution
        self._output_conv = Conv2D(
            filters=self._num_filters * 2,
            kernel_size=(1, 1), 
            padding='same', 
            activation=None
        )

    def apply_energy_preservation(self, z_complex, energy_input):
        energy_output = tf.reduce_mean(tf.abs(z_complex)**2,
                                      axis=[1,2,3,4], keepdims=True) + 1e-8
        scaling_factor = tf.sqrt(energy_input / energy_output)
        return z_complex * tf.cast(scaling_factor, z_complex.dtype)

    def call(self, inputs):
        x = inputs  # [batch, tx_ant, sym, subc]
        energy_input = tf.reduce_mean(tf.abs(x)**2)

        # Transpose to [batch, sym, subc, tx_ant] for conv operations
        x_t = tf.transpose(x, [0, 2, 3, 1])
        xr, xi = tf.math.real(x_t), tf.math.imag(x_t)
        x_in = tf.concat([xr, xi], axis=-1)

        # Forward pass through the network
        h = self._input_conv_x(x_in)
        h = self._initial_res_block(h)
        z = self._projection_conv(h)
        
        # Apply all residual blocks
        for res_block in self._res_blocks:
            z = res_block(z)
        
        z = self._output_conv(z)

        # Add skip connection and convert to complex
        skip = tf.complex(xr, xi)
        z_complex = tf.complex(z[...,:self._num_filters], z[...,self._num_filters:]) + skip
        
        # Transpose back to [batch, tx_ant, sym, subc] and add final dimension
        z_complex = tf.transpose(z_complex, [0, 3, 1, 2])[..., tf.newaxis]

        # Apply energy preservation
        z_complex = self.apply_energy_preservation(z_complex, energy_input)

        return z_complex
    
###############################################################################
# NeuralPrecoder
###############################################################################
class NeuralPrecoder(Layer):
    r"""
    A neural precoder-like network with five experiment modes:
      - 'default': standard CNN with non-linear ResidualBlocks
      - 'linear': per-RE pointwise linear mapping (1×1 conv)
      - 'linear_cnn': purely linear CNN (stack of convs, no activations)
      - '1x1', 'time1d', 'freq1d': axis-specific ablations on the standard CNN
      - 'permute': random subcarrier permutation on the default CNN path

    The network structure for 'default' (and its 1×1/freq1d/time1d variants) is:
      1) Input Conv2D → 2) ResidualBlock → 3) Projection Conv2D →
      4) ResidualBlock ×4 → 5) Output Conv2D → Skip connection → Energy norm

    Input:
      x : [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
    Output:
      [batch, 1, num_ofdm_symbols, num_subcarriers], tf.complex
    """
    def __init__(self, num_conv_channels, num_filters, experiment="default", permute_seed=42, **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._num_filters = num_filters
        self.experiment = experiment
        self.permute_seed = permute_seed
        self.kwargs = kwargs

    def build(self, input_shape):
        # permutation indices if needed
        if self.experiment == "permute":
            num_sym, num_subc = input_shape[2], input_shape[3]
            N = num_sym * num_subc
            perm = tf.random.shuffle(tf.range(N), seed=self.permute_seed)
            self.perm_idx    = perm
            self.inv_perm_idx = tf.argsort(perm)
        if self.experiment == "per_tone":
            # learn one complex gain per OFDM symbol × subcarrier
            num_sym, num_subc = input_shape[2], input_shape[3]
            self.w_real = self.add_weight("w_real",
                shape=(num_sym, num_subc),
                initializer="ones",
                trainable=True)
            self.w_imag = self.add_weight("w_imag",
                shape=(num_sym, num_subc),
                initializer="zeros",
                trainable=True)

        # kernel selector for default variants
        def kernel_for(default):
            if self.experiment == "1x1": return (1,1)
            if self.experiment == "freq1d": return (1, default[1])
            if self.experiment == "time1d": return (default[0],1)
            return default

        # Layers for 'default' modes
        if self.experiment in ("default","1x1","freq1d","time1d","permute", "block_mask"):
            self._input_conv_x = Conv2D(
                filters=self._num_conv_channels,
                kernel_size=kernel_for((3,3)), padding='same', activation=None)
            self._res_block_x = ResidualBlock(
                in_channels=self._num_conv_channels,
                out_channels=2*self._num_conv_channels,
                kernel_size=kernel_for((7,5)), dilation_rate=kernel_for((7,2)))
            self._projection_conv = Conv2D(
                filters=2*self._num_conv_channels,
                kernel_size=(1,1), padding='same', activation=None)
            self._res_block_1 = ResidualBlock(
                in_channels=2*self._num_conv_channels,
                out_channels=2*self._num_conv_channels,
                kernel_size=kernel_for((7,5)), dilation_rate=kernel_for((7,1)))
            self._res_block_2 = ResidualBlock(
                in_channels=2*self._num_conv_channels,
                out_channels=2*self._num_conv_channels,
                kernel_size=kernel_for((5,3)), dilation_rate=kernel_for((1,2)))
            self._res_block_3 = ResidualBlock(
                in_channels=2*self._num_conv_channels,
                out_channels=2*self._num_conv_channels,
                kernel_size=kernel_for((5,3)), dilation_rate=kernel_for((1,2)))
            self._res_block_4 = ResidualBlock(
                in_channels=2*self._num_conv_channels,
                out_channels=2*self._num_conv_channels,
                kernel_size=kernel_for((3,3)), dilation_rate=kernel_for((1,1)))
            self._output_conv = Conv2D(
                filters=self._num_filters * 2,
                kernel_size=(1,1), padding='same', activation=None)

        # 'linear': 1×1 pointwise
        elif self.experiment == "linear":
            self._linear_conv = Conv2D(
                filters=self._num_filters * 2,
                kernel_size=(1,1), padding='same', activation=None)

        # 'linear_cnn': stack of linear convs + final 1×1
        elif self.experiment == "linear_cnn":
            self._lin_conv1 = Conv2D(
                filters=self._num_conv_channels,
                kernel_size=(3,3), padding='same', activation=None)
            self._lin_conv2 = Conv2D(
                filters=self._num_conv_channels,
                kernel_size=(3,3), padding='same', activation=None)
            self._lin_conv3 = Conv2D(
                filters=self._num_conv_channels,
                kernel_size=(3,3), padding='same', activation=None)
            self._lin_conv4 = Conv2D(
                filters=self._num_conv_channels,
                kernel_size=(3,3), padding='same', activation=None)
            self._lin_out = Conv2D(
                filters=self._num_filters * 2,
                kernel_size=(1,1), padding='same', activation=None)

        elif self.experiment == "pos_enc":
            num_sym, num_subc = input_shape[2], input_shape[3]
            # Create positional encodings with extra dimensions for broadcasting
            self.pos_sym = self.add_weight("pos_sym",
                            shape=(1, num_sym, 1, 1),  # [1, sym, 1, 1]
                            initializer="zeros",
                            trainable=True)
            self.pos_subc = self.add_weight("pos_subc",
                            shape=(1, 1, num_subc, 1),  # [1, 1, subc, 1]
                            initializer="zeros",
                            trainable=True)

        # elif self.experiment == "mixer":
        #     from tensorflow.keras.layers import LayerNormalization, Dense
        #     # token-mix MLP
        #     self.mix_ln1 = LayerNormalization()
        #     self.mix_fc1 = Dense(self._num_conv_channels*2, activation="gelu")
        #     self.mix_fc2 = Dense(self._num_conv_channels*2)
        #     # channel-mix MLP
        #     self.mix_ln2 = LayerNormalization()
        #     self.mix_fc3 = Dense(self._num_conv_channels*2, activation="gelu")
        #     self.mix_fc4 = Dense(self._num_conv_channels*2)
        #     self.mix_out = Dense(self._num_filters*2)  # back to 2 real+imag channels

        # elif self.experiment == "attention":
        #     from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dense
        #     self.attn = MultiHeadAttention(num_heads=4, key_dim=self._num_conv_channels//4)
        #     self.attn_ln = LayerNormalization()
        #     self.attn_out = Dense(self._num_filters*2)
        elif self.experiment == "mixer":
            from tensorflow.keras.layers import LayerNormalization, Dense
            # Get input channels (2 channels per tx antenna)
            in_channels = input_shape[1] * 2  # tx_ant * 2 (real + imag)
            
            # token-mix MLP
            self.mix_ln1 = LayerNormalization()
            self.mix_fc1 = Dense(self._num_conv_channels*2, activation="gelu")
            self.mix_fc2 = Dense(in_channels)  # Must match input channels for skip connection
            
            # channel-mix MLP
            self.mix_ln2 = LayerNormalization()
            self.mix_fc3 = Dense(self._num_conv_channels*2, activation="gelu")
            self.mix_fc4 = Dense(in_channels)  # Must match input channels for skip connection
            
            # Output projection to 2 channels (real + imag)
            self.mix_out = Dense(2)  # Final output is just 2 channels

        elif self.experiment == "attention":
            from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dense
            # Get input channels
            in_channels = input_shape[1] * 2  # tx_ant * 2 (real + imag)
            
            self.attn = MultiHeadAttention(num_heads=4, key_dim=self._num_conv_channels//4)
            self.attn_ln = LayerNormalization()
            self.attn_out = Dense(2)  # Just 2 channels for output

        elif self.experiment == "axial_attention":
            from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dense
            # Time-axis attention
            self.time_attn = MultiHeadAttention(num_heads=4, key_dim=self._num_conv_channels//4)
            self.time_ln = LayerNormalization()
            # Frequency-axis attention
            self.freq_attn = MultiHeadAttention(num_heads=4, key_dim=self._num_conv_channels//4)
            self.freq_ln = LayerNormalization()
            # Output projection
            self.attn_out = Dense(2)

        if self.experiment == "block_mask":
            # randomly zero entire OFDM-symbol rows or subcarrier columns
            self.mask_prob = self.kwargs.get('mask_prob', 0.1)
            if self.mask_prob < 0.0 or self.mask_prob > 1.0:
                raise ValueError("mask_prob must be in [0,1]")

    def apply_energy_preservation(self, z_complex, energy_input):
        energy_output = tf.reduce_mean(tf.abs(z_complex)**2,
                                      axis=[1,2,3,4], keepdims=True) + 1e-8
        scaling_factor = tf.sqrt(energy_input / energy_output)
        return z_complex * tf.cast(scaling_factor, z_complex.dtype)

    def call(self, inputs):
        x = inputs  # [batch, tx_ant, sym, subc]
        energy_input = tf.reduce_mean(tf.abs(x)**2)

        # ─── Define dynamic shape vars ──────────────────────────
        shape     = tf.shape(x)         # returns [batch, tx_ant, sym, subc]
        batch     = shape[0]            # batch size
        tx        = shape[1]            # number of transmit antennas
        num_sym   = shape[2]            # OFDM symbol count
        num_subc  = shape[3]            # subcarrier count
        B, T, S, C = shape[0], shape[1], shape[2], shape[3]

        # at top of call(), after computing `energy_input`:
        if self.experiment == "per_tone":
            # apply the learned complex scaling and immediately return
            # build complex weight tensor of shape [1,1,num_sym,num_subc]
            w = tf.complex(self.w_real, self.w_imag)          # [sym, subc]
            w = tf.reshape(w, [1, 1, tf.shape(w)[0], tf.shape(w)[1]])
            x_scaled = inputs * w                             # broadcast over batch & tx_ant
            # collapse tx_ant into one stream
            z = tf.reduce_sum(x_scaled, axis=1)               # [batch, sym, subc]
            z = tf.expand_dims(z, axis=1)                     # [batch,1,sym,subc]
            z = tf.expand_dims(z, axis=-1)                     # [batch, 1, sym, subc, 1]

            # energy‐norm and return
            return self.apply_energy_preservation(z, energy_input)

        # permute if needed
        if self.experiment == "permute":
            # flatten grid to length N and permute
            x_flat = tf.reshape(x, [batch, tx, num_sym * num_subc])
            x_flat = tf.gather(x_flat, self.perm_idx, axis=2)
            x     = tf.reshape(x_flat, [batch, tx, num_sym, num_subc])

        # default CNN path
        if self.experiment in ("default","1x1","freq1d","time1d","permute", "block_mask"):
            x_t = tf.transpose(x, [0,2,3,1])
            xr, xi = tf.math.real(x_t), tf.math.imag(x_t)
            x_in = tf.concat([xr, xi], axis=-1)
            if self.experiment == "block_mask" and tf.keras.backend.learning_phase():
                # randomly zero entire OFDM-symbol rows or subcarrier columns
                mask_r = tf.cast(tf.random.uniform([xr.shape[0], 1]) > self.mask_prob, x_in.dtype)
                mask_c = tf.cast(tf.random.uniform([1, xr.shape[1]]) > self.mask_prob, x_in.dtype)
                mask = mask_r * mask_c  # outer product mask of shape [S, C]
                x_in = x_in * tf.expand_dims(mask, axis=0)
            h = self._input_conv_x(x_in)
            h = self._res_block_x(h)
            z = self._projection_conv(h)
            z = self._res_block_1(z)
            z = self._res_block_2(z)
            z = self._res_block_3(z)
            z = self._res_block_4(z)
            z = self._output_conv(z)
            skip = tf.complex(xr, xi)
            z_complex = tf.complex(z[...,:self._num_filters], z[...,self._num_filters:]) + skip
            z_complex = tf.transpose(z_complex, [0,3,1,2])[..., tf.newaxis]

        # linear pointwise
        elif self.experiment == "linear":
            x_t = tf.transpose(x, [0,2,3,1])
            x_in = tf.concat([tf.math.real(x_t), tf.math.imag(x_t)], axis=-1)
            z = self._linear_conv(x_in)
            z_complex = tf.complex(z[...,:self._num_filters], z[...,self._num_filters:])
            z_complex = tf.transpose(z_complex, [0,3,1,2])[..., tf.newaxis]

        # linear CNN stack
        elif self.experiment == "linear_cnn":
            x_t = tf.transpose(x, [0,2,3,1])
            h = tf.concat([tf.math.real(x_t), tf.math.imag(x_t)], axis=-1)
            h = self._lin_conv1(h)
            h = self._lin_conv2(h)
            h = self._lin_conv3(h)
            h = self._lin_conv4(h)
            z = self._lin_out(h)
            z_complex = tf.complex(z[...,:self._num_filters], z[...,self._num_filters:])
            z_complex = tf.transpose(z_complex, [0,3,1,2])[..., tf.newaxis]
                                         # scale each RE

        elif self.experiment == "pos_enc":
            # Transpose to [batch, sym, subc, tx_ant]
            x_t = tf.transpose(x, [0, 2, 3, 1])
            xr, xi = tf.math.real(x_t), tf.math.imag(x_t)
            
            # Add positional encodings (broadcast along batch and tx_ant dimensions)
            xr = xr + self.pos_sym + self.pos_subc
            xi = xi + self.pos_sym + self.pos_subc
            
            # Convert back to complex and reshape
            z_complex = tf.complex(xr, xi)
            z_complex = tf.transpose(z_complex, [0, 3, 1, 2])
            z_complex = z_complex[..., tf.newaxis]  # Add trailing dim [batch, 1, sym, subc, 1]

        # elif self.experiment == "mixer":
        #     # Transpose to [batch, sym, subc, tx_ant]
        #     x_t = tf.transpose(x, [0, 2, 3, 1])
        #     xr, xi = tf.math.real(x_t), tf.math.imag(x_t)
        #     x_in = tf.concat([xr, xi], axis=-1)  # [batch, sym, subc, 2*tx_ant]
            
        #     # Flatten to tokens
        #     tokens = tf.reshape(x_in, [batch, num_sym*num_subc, -1])  # [batch, sym*subc, 2*tx_ant]
            
        #     # Token-mixing MLP
        #     y = self.mix_ln1(tokens)
        #     y = self.mix_fc1(y)
        #     y = self.mix_fc2(y)
        #     y = tokens + y  # Skip connection
            
        #     # Channel-mixing MLP
        #     z = self.mix_ln2(y)
        #     z = self.mix_fc3(z)
        #     z = self.mix_fc4(z)
        #     z = y + z  # Skip connection
            
        #     # Output projection
        #     z = self.mix_out(z)  # [batch, sym*subc, 2]
            
        #     # Reshape back to grid and convert to complex
        #     z = tf.reshape(z, [batch, num_sym, num_subc, 2])  # [batch, sym, subc, 2]
        #     z_complex = tf.complex(z[..., 0], z[..., 1])  # [batch, sym, subc]
            
        #     # Transpose and add dimensions
        #     z_complex = tf.transpose(z_complex, [0, 3, 1, 2])  # Should result in [batch, 1, sym, subc]
        #     z_complex = z_complex[..., tf.newaxis]  # Add trailing dim

        # elif self.experiment == "attention":
        #     # Transpose to [batch, sym, subc, tx_ant]
        #     x_t = tf.transpose(x, [0, 2, 3, 1])
        #     xr, xi = tf.math.real(x_t), tf.math.imag(x_t)
        #     x_in = tf.concat([xr, xi], axis=-1)  # [batch, sym, subc, 2*tx_ant]
            
        #     # Flatten to tokens
        #     tokens = tf.reshape(x_in, [batch, num_sym*num_subc, -1])  # [batch, sym*subc, 2*tx_ant]
            
        #     # Self-attention with skip connection
        #     attn_out = self.attn(tokens, tokens)
        #     attn_out = self.attn_ln(attn_out + tokens)  # Skip connection with layer norm
            
        #     # Output projection
        #     z = self.attn_out(attn_out)  # [batch, sym*subc, 2]
            
        #     # Reshape back to grid and convert to complex
        #     z = tf.reshape(z, [batch, num_sym, num_subc, 2])  # [batch, sym, subc, 2]
        #     z_complex = tf.complex(z[..., 0], z[..., 1])  # [batch, sym, subc]
            
        #     # Transpose and add dimensions to match output format
        #     z_complex = tf.transpose(z_complex, [0, 3, 1, 2])  # [batch, ??, sym, subc]
        #     z_complex = z_complex[..., tf.newaxis]  # Add trailing dim

        elif self.experiment == "mixer":
            # Transpose to [batch, sym, subc, tx_ant]
            x_t = tf.transpose(x, [0, 2, 3, 1])
            xr, xi = tf.math.real(x_t), tf.math.imag(x_t)
            x_in = tf.concat([xr, xi], axis=-1)  # [batch, sym, subc, 2*tx_ant]
            
            # Save input for skip connections
            orig_shape = tf.shape(x_in)
            input_channels = orig_shape[-1]
            
            # Flatten to tokens
            tokens = tf.reshape(x_in, [batch, num_sym*num_subc, input_channels])
            
            # Token-mixing MLP with proper dimensions
            y = self.mix_ln1(tokens)
            y = self.mix_fc1(y)
            y = self.mix_fc2(y)  # Output shape matches input for skip connection
            y = tokens + y
            
            # Channel-mixing MLP
            z = self.mix_ln2(y)
            z = self.mix_fc3(z)
            z = self.mix_fc4(z)  # Output shape matches input for skip connection
            z = y + z
            
            # Output projection to just 2 channels (real, imag)
            z = self.mix_out(z)  # [batch, sym*subc, 2]
            
            # Reshape back to grid
            z = tf.reshape(z, [batch, num_sym, num_subc, 2])
            
            # Convert to complex
            z_complex = tf.complex(z[..., 0], z[..., 1])  # [batch, sym, subc]
            
            # Reshape to match expected output
            z_complex = tf.expand_dims(z_complex, axis=1)  # [batch, 1, sym, subc]
            z_complex = tf.expand_dims(z_complex, axis=-1)  # [batch, 1, sym, subc, 1]

        elif self.experiment == "attention":
            # Transpose to [batch, sym, subc, tx_ant]
            x_t = tf.transpose(x, [0, 2, 3, 1])
            xr, xi = tf.math.real(x_t), tf.math.imag(x_t)
            x_in = tf.concat([xr, xi], axis=-1)  # [batch, sym, subc, 2*tx_ant]
            
            # Get input channels
            input_channels = tf.shape(x_in)[-1]
            
            # Flatten to tokens
            tokens = tf.reshape(x_in, [batch, num_sym*num_subc, input_channels])
            
            # Self-attention with skip connection
            attn_out = self.attn(tokens, tokens)
            attn_out = self.attn_ln(attn_out + tokens)
            
            # Output projection to just 2 channels (real, imag)
            z = self.attn_out(attn_out)  # [batch, sym*subc, 2]
            
            # Reshape back to grid
            z = tf.reshape(z, [batch, num_sym, num_subc, 2])
            
            # Convert to complex
            z_complex = tf.complex(z[..., 0], z[..., 1])  # [batch, sym, subc]
            
            # Reshape to match expected output
            z_complex = tf.expand_dims(z_complex, axis=1)  # [batch, 1, sym, subc]
            z_complex = tf.expand_dims(z_complex, axis=-1)  # [batch, 1, sym, subc, 1]

        elif self.experiment == "axial_attention":
            # Transform to [batch, sym, subc, tx_ant*2]
            x_t = tf.transpose(x, [0, 2, 3, 1])
            xr, xi = tf.math.real(x_t), tf.math.imag(x_t)
            x_in = tf.concat([xr, xi], axis=-1)
            
            # Time-axis attention (attend along OFDM symbols)
            # Reshape to [batch*subc, sym, features]
            time_tokens = tf.reshape(x_in, [batch*num_subc, num_sym, -1])
            # Apply attention along time axis
            time_out = self.time_attn(time_tokens, time_tokens)
            time_out = self.time_ln(time_out + time_tokens)
            
            # Reshape back and transpose for frequency attention
            time_out = tf.reshape(time_out, [batch, num_subc, num_sym, -1])
            time_out = tf.transpose(time_out, [0, 2, 1, 3])  # [batch, sym, subc, features]
            
            # Frequency-axis attention (attend along subcarriers)
            # Reshape to [batch*sym, subc, features]
            freq_tokens = tf.reshape(time_out, [batch*num_sym, num_subc, -1])
            # Apply attention along frequency axis
            freq_out = self.freq_attn(freq_tokens, freq_tokens)
            freq_out = self.freq_ln(freq_out + freq_tokens)
            
            # Reshape back to grid
            z = tf.reshape(freq_out, [batch, num_sym, num_subc, -1])
            
            # Project to 2 channels and create complex output
            z = self.attn_out(z)  # [batch, sym, subc, 2]
            z_complex = tf.complex(z[..., 0], z[..., 1])
            
            # Format output
            z_complex = tf.expand_dims(z_complex, axis=1)  # [batch, 1, sym, subc]
            z_complex = tf.expand_dims(z_complex, axis=-1)  # [batch, 1, sym, subc, 1]
    
        # energy norm
        z_complex = self.apply_energy_preservation(z_complex, energy_input)

        # inverse permute
        if self.experiment == "permute":
            z_flat = tf.reshape(z_complex, [batch, 1, num_sym * num_subc])
            z_flat = tf.gather(z_flat, self.inv_perm_idx, axis=2)
            z_complex = tf.reshape(z_flat, [batch, 1, num_sym, num_subc])
        return z_complex


    
###############################################################################
# NeuralPrecoder
###############################################################################
# class NeuralPrecoder(Layer):
#     r"""
#     A neural precoder-like network with:
#       - An input Conv2D for x with self._num_conv_channels filters.
#       - A ResidualBlock that projects from self._num_conv_channels to 2*self._num_conv_channels.
#       - A projection Conv2D that outputs 2*self._num_conv_channels filters.
#       - 4 main ResidualBlocks operating at 2*self._num_conv_channels channels.
#       - A final Conv2D that produces 2*num_filters channels (for real and imaginary parts).
#       - A skip connection from the original x.

#     All layers assume channels-last format: [batch, sym, subc, channel].

#     Input:
#       x : [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex

#     Output:
#       [batch, 1, num_ofdm_symbols, num_subcarriers], tf.complex
#     """
#     def __init__(self, num_conv_channels, num_filters, center = False, **kwargs):
#         super().__init__(**kwargs)
#         self._num_conv_channels = num_conv_channels
#         self._num_filters = num_filters
#         self._num_conv_channelsenter = center

#     def build(self, input_shape):
#         # Branch for x:
#         # 1) Input conv: uses self._num_conv_channels filters.
#         self._input_conv_x = Conv2D(filters=self._num_conv_channels,
#                                     kernel_size=(3,3),
#                                     dilation_rate=(1,1),
#                                     padding='same',
#                                     activation=None)
#         # 2) Residual block for x: projects from self._num_conv_channels to 2*self._num_conv_channels.
#         self._res_block_x = ResidualBlock(in_channels=self._num_conv_channels,
#                                           out_channels=2*self._num_conv_channels,
#                                           kernel_size=(7,5),
#                                           dilation_rate=(7,2))
#         # 3) Projection conv: now outputs 2*self._num_conv_channels filters.
#         self._projection_conv = Conv2D(filters=2*self._num_conv_channels,
#                                        kernel_size=(1,1),
#                                        padding='same',
#                                        activation=None)
#         # 4) Four main residual blocks (maintaining 2*self._num_conv_channels).
#         self._res_block_1 = ResidualBlock(in_channels=2*self._num_conv_channels,
#                                           out_channels=2*self._num_conv_channels,
#                                           kernel_size=(7,5),
#                                           dilation_rate=(7,1))
#         self._res_block_2 = ResidualBlock(in_channels=2*self._num_conv_channels,
#                                           out_channels=2*self._num_conv_channels,
#                                           kernel_size=(5,3),
#                                           dilation_rate=(1,2))
#         self._res_block_3 = ResidualBlock(in_channels=2*self._num_conv_channels,
#                                           out_channels=2*self._num_conv_channels,
#                                           kernel_size=(5,3),
#                                           dilation_rate=(1,2))
#         self._res_block_4 = ResidualBlock(in_channels=2*self._num_conv_channels,
#                                           out_channels=2*self._num_conv_channels,
#                                           kernel_size=(3,3),
#                                           dilation_rate=(1,1))
#         # 5) Final output conv: produces 2*num_filters channels (for real and imaginary parts).
#         self._output_conv = Conv2D(filters=self._num_filters * 2,
#                                    kernel_size=(1,1),
#                                    dilation_rate=(1,1),
#                                    padding='same',
#                                    activation=None)
        
#     def apply_energy_preservation(self, z_complex, energy_input):
#         """Apply energy preservation scaling to the output."""
#         # Compute the energy of the processed signal

#         energy_output = tf.reduce_mean(tf.abs(z_complex)**2, axis=[1,2,3,4], keepdims=True) + 1e-8
        
#         # Compute scaling factor to preserve energy
#         scaling_factor = tf.sqrt(energy_input / energy_output)
        
#         # Scale the processed signal
#         z_complex = z_complex * tf.cast(scaling_factor, z_complex.dtype)
        
#         return z_complex
    
#     def call(self, inputs):
#         """
#         Input:
#           x : [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
#         """
#         x = inputs  # [batch, tx_ant, sym, subc]
#         # Move tx_ant to the last dimension: [batch, sym, subc, tx_ant]
#         energy_input = tf.reduce_mean(tf.abs(x)**2)

#         x = tf.transpose(x, [0, 2, 3, 1])
#         # Separate real and imaginary parts.
#         x_real = tf.math.real(x)
#         x_imag = tf.math.imag(x)
#         # Concatenate real and imaginary parts along the channel dimension.
#         x_in = tf.concat([x_real, x_imag], axis=-1)
#         # Process the branch: input conv then residual block.
#         x_in = self._input_conv_x(x_in)         # [batch, sym, subc, num_conv_channels]
#         x_in = self._res_block_x(x_in)            # -> [batch, sym, subc, 2*num_conv_channels]
#         # Merge features using the projection conv.
#         z = self._projection_conv(x_in)           # [batch, sym, subc, 2*num_conv_channels]
#         # Pass throuxgh the four main residual blocks.
#         z = self._res_block_1(z)
#         z = self._res_block_2(z)
#         z = self._res_block_3(z)
#         z = self._res_block_4(z)
#         # Final output conv produces 2*num_filters channels.
#         z = self._output_conv(z)
#         # Split channels into real and imaginary parts.
#         z_real = z[..., :self._num_filters]
#         z_imag = z[..., self._num_filters:]
#         z_complex = tf.complex(z_real, z_imag)
#         # Add skip connection from original x (using its real and imaginary parts).
#         skip_x = tf.complex(x_real, x_imag)
#         z_complex = z_complex + skip_x
#         # Rearrange to [batch, 1, sym, subc]
#         z_complex = tf.transpose(z_complex, [0, 3, 1, 2])
#         z_complex = tf.expand_dims(z_complex, axis=1)

#         z_complex = self.apply_energy_preservation(z_complex, energy_input)
#         return z_complex
    
# class LastTwoTransposeConv1D(Layer):
#     def __init__(self, filters, kernel_size, **kwargs):
#         super().__init__()
#         self.conv = Conv1D(filters, kernel_size, **kwargs)

#     def call(self, x):
#         x = tf.transpose(x, perm=[*range(tf.rank(x) - 2), -1, -2])  # swap last two
#         x = self.conv(x)
#         x = tf.transpose(x, perm=[*range(tf.rank(x) - 2), -1, -2])  # swap back
#         return x

class ToyPrecoder(Layer):
    def __init__(self, num_conv_channels_precoder, precoder_mode, **kwargs):
        super().__init__()
        self.mode = precoder_mode
        self.num_channels = num_conv_channels_precoder
        self.sigma = kwargs.get('sigma', 1.0)


        if precoder_mode == "toy":
            self._precoder = Conv2D(self.num_channels, (5, 5), padding='same', activation=None)

        elif precoder_mode == "toy_freq":
            self._precoder = Conv1D(self.num_channels, 5, padding='same', activation=None)

        elif precoder_mode == "toy_time":
            self._precoder = Conv1D(self.num_channels, 7, padding='same', activation=None)

        elif precoder_mode == "toy_f1":
            self._precoder = Conv2D(self.num_channels, (1,1), padding='same', activation=None)

        elif precoder_mode == "toy_bn":
            self._precoder = Conv2D(self.num_channels, (5, 5), padding='same', activation=None)
            self._bn = BatchNormalization()

        elif precoder_mode == "toy_3bn":
            self._precoder = Conv2D(self.num_channels, (3, 3), padding='same', activation=None)
            self._bn = BatchNormalization()

        elif precoder_mode == "toy_7bn":
            self._precoder = Conv2D(self.num_channels, (7, 7), padding='same', activation=None)
            self._bn = BatchNormalization()

        elif precoder_mode == "toy_75bn":
            self._precoder = Conv2D(self.num_channels, (7, 5), padding='same', activation=None)
            self._bn = BatchNormalization()

        elif precoder_mode == "toy_bn2":
            self._precoder1 = Conv2D(self.num_channels, (5, 5), padding='same', activation=None)
            self._bn = BatchNormalization()
            self._precoder2 = Conv2D(self.num_channels, (5, 5), padding='same', activation=None)

        elif precoder_mode == "toy_bn3":
            self._precoder1 = Conv2D(self.num_channels, (5, 5), padding='same', activation=None)
            self._bn1 = BatchNormalization()
            self._precoder2 = Conv2D(self.num_channels, (5, 5), padding='same', activation=None)
            self._bn2 = BatchNormalization()
            self._precoder3 = Conv2D(self.num_channels, (5, 5), padding='same', activation=None)

        elif precoder_mode == "toy_bn2_relu":
            self._precoder1 = Conv2D(self.num_channels, (5, 5), padding='same', activation='relu')
            self._bn = BatchNormalization()
            self._precoder2 = Conv2D(self.num_channels, (5, 5), padding='same', activation=None)

        elif precoder_mode == "toy_bn3_relu":
            self._precoder1 = Conv2D(self.num_channels, (5, 5), padding='same', activation='relu')
            self._bn1 = BatchNormalization()
            self._precoder2 = Conv2D(self.num_channels, (5, 5), padding='same', activation='relu')
            self._bn2 = BatchNormalization()
            self._precoder3 = Conv2D(self.num_channels, (5, 5), padding='same', activation=None)

        elif precoder_mode == "toy_bn7":
            self._precoder1 = Conv2D(self.num_channels, (7, 7), padding='same', activation=None)
            self._bn = BatchNormalization()
            self._precoder2 = Conv2D(self.num_channels, (7, 7), padding='same', activation=None)

        elif precoder_mode == "toy_bn7_relu":
            self._precoder1 = Conv2D(self.num_channels, (7, 7), padding='same', activation='relu')
            self._bn = BatchNormalization()
            self._precoder2 = Conv2D(self.num_channels, (7, 7), padding='same', activation=None)
        
        elif precoder_mode == "toy_gaussian":
            # Depthwise smoothing: each real/imag channel convolved independently
            in_ch = self.num_channels
            # Create a fixed 5x5 Gaussian kernel
            kernel_2d = self._make_gaussian_kernel(5, self.sigma)
            weights = np.zeros((5, 5, in_ch, self.num_channels), dtype=np.float32)

            # Fill all input-output connections with same spatial kernel
            for c1 in range(in_ch):  # input channels
                for c2 in range(self.num_channels):  # output channels
                    weights[:, :, c1, c2] = kernel_2d

            self._precoder = Conv2D(
                self.num_channels,
                (5, 5),
                padding='same',
                use_bias=False,
                trainable=False,
                groups=1,  # fully connected conv
                kernel_initializer=tf.constant_initializer(weights),
            )

            # BatchNorm to let model re-scale/re-center each channel
            self._bn = BatchNormalization()

        else:
            raise ValueError(f"Unsupported mode: {precoder_mode}")

    def _make_gaussian_kernel(self, k, sigma):
        ax = np.arange(k) - (k - 1) / 2.0
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
        kernel = kernel / np.sum(kernel)
        return kernel.astype(np.float32)

    def apply_energy_preservation(self, z_complex, energy_input):
        """Apply energy preservation scaling to the output."""
        # Compute the energy of the processed signal
        energy_output = tf.reduce_mean(tf.abs(z_complex)**2, axis=[1,2,3,4], keepdims=True) + 1e-8
        
        # Compute scaling factor to preserve energy
        scaling_factor = tf.sqrt(energy_input / energy_output)
        
        # Scale the processed signal
        z_complex = z_complex * tf.cast(scaling_factor, z_complex.dtype)
        
        return z_complex
    
    def call(self, inputs, training=None):
        """
        inputs: complex tensor of shape [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers]
        """
        # [B, C, T, F]
        x = inputs

        # Optional: track energy before processing
        energy_input = tf.reduce_mean(tf.abs(x) ** 2)

        # Move tx_ant to last: [B, T, F, C]
        x = tf.transpose(x, [0, 2, 3, 1])

        # Split real and imag: [B, T, F, 2*C]
        x_real = tf.math.real(x)
        x_imag = tf.math.imag(x)
        x = tf.concat([x_real, x_imag], axis=-1)

        if self.mode == "toy":
            # Directly apply Conv2D: [B, T, F, 2*C] → [B, T, F, num_channels]
            x_out = self._precoder(x)

        elif self.mode == "toy_freq":
            # Reshape: (B*T) x F x 2C
            B, T, F, C2 = tf.unstack(tf.shape(x))
            x_reshaped = tf.reshape(x, [B * T, F, C2])
            x_conv = self._precoder(x_reshaped)  # Conv1D over frequency
            x_out = tf.reshape(x_conv, [B, T, F, -1])

        elif self.mode == "toy_time":
            # Conv1D along time: uses last-two-dim transpose
            B, T, F, C2 = tf.unstack(tf.shape(x))
            x = tf.transpose(x, [0, 2, 1, 3])  # [B, F, T, C]
            x = tf.reshape(x, [B * F, T, C2])  # group across frequency
            x_conv = self._precoder(x)        # Conv1D over time
            x_out = tf.reshape(x_conv, [B, F, T, -1])
            x_out = tf.transpose(x_out, [0, 2, 1, 3])  # back to [B, T, F, C]

        elif self.mode == "toy_f1":
            # Conv2D with 1x1 kernel: [B, T, F, 2*C] → [B, T, F, num_channels]
            x_out = self._precoder(x)

        elif self.mode == "toy_gaussian":
            x_out = self._precoder(x)
            x_out = self._bn(x_out, training=training)

        elif self.mode in ["toy_bn", "toy_3bn", "toy_7bn", "toy_75bn"]:
            # Apply Conv2D and BatchNorm
            x_out = self._precoder(x)
            x_out = self._bn(x_out, training=training)

        elif self.mode in ["toy_bn2", "toy_bn2_relu", "toy_bn7", "toy_bn7_relu"]:
            # Apply Conv2D and BatchNorm
            x_out = self._precoder1(x)
            x_out = self._bn(x_out, training=training)
            x_out = self._precoder2(x)

        elif self.mode in ["toy_bn3_relu", "toy_bn3"]:
            # Apply Conv2D and BatchNorm
            x_out = self._precoder1(x)
            x_out = self._bn1(x_out, training=training)
            x_out = self._precoder2(x)
            x_out = self._bn2(x_out, training=training)
            x_out = self._precoder3(x)

        else:
            raise ValueError(f"Invalid mode: {self.mode}")

        z_real = x_out[..., :1]
        z_imag = x_out[..., 1:]
        z_complex = tf.complex(z_real, z_imag)

        z_complex = tf.transpose(z_complex, [0, 3, 1, 2])
        z_complex = tf.expand_dims(z_complex, axis=1)

        z_complex = self.apply_energy_preservation(z_complex, energy_input)

        return z_complex

    



###############################################################################
# NeuralPrecoder with SIP
###############################################################################
class NeuralPrecoderSIP(Layer):
    r"""
    A neural precoder-like network with:
      - An input Conv2D for x with self._num_conv_channels filters.
      - A ResidualBlock that projects from self._num_conv_channels to 2*self._num_conv_channels.
      - A projection Conv2D that outputs 2*self._num_conv_channels filters.
      - 4 main ResidualBlocks operating at 2*self._num_conv_channels channels.
      - A final Conv2D that produces 2*num_filters channels (for real and imaginary parts).
      - A skip connection from the original x.

    All layers assume channels-last format: [batch, sym, subc, channel].

    Input:
      x : [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex

    Output:
      [batch, 1, num_ofdm_symbols, num_subcarriers], tf.complex
    """
    def __init__(self, num_conv_channels, num_filters, **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._num_filters = num_filters

    def build(self, input_shape):
        # Create the trainable pilot allocation matrix.
        self._A = tf.Variable(tf.random.normal([1, 14, 72], mean=-1, stddev=0.1), trainable=True)
        
        # Compute sip_pilots once based on the fixed dimensions from input_shape.
        # input_shape is [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers].
        tx_range = tf.range(input_shape[1])         # Number of transmit antennas.
        ofdm_range = tf.range(input_shape[2])         # Number of OFDM symbols.
        subcarrier_range = tf.range(input_shape[3])   # Number of subcarriers.
        tx, ofdm, subcarrier = tf.meshgrid(tx_range, ofdm_range, subcarrier_range, indexing='ij')
        
        # For positions where (tx + ofdm + subcarrier) is even, use -1.0; otherwise, use +1.0.
        alternating_real = tf.where((tx + ofdm + subcarrier) % 2 == 0,
                                     tf.cast(-1.0, tf.float32),
                                     tf.cast(1.0, tf.float32))
        # Create an imaginary part filled with zeros.
        alternating_imag = tf.zeros_like(alternating_real)

        self._sip_pilots = tf.expand_dims(tf.complex(alternating_real, alternating_imag), axis=0)

    def call(self, inputs):
        """
        Input:
          x : [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        """
        A_processed = tf.cast(tf.sigmoid(self._A), dtype=inputs.dtype)
        x = tf.sqrt(1 - A_processed) * inputs + tf.sqrt(A_processed) * self._sip_pilots

        x = tf.expand_dims(x, axis=1)
        return x


###############################################################################
# NeuralReceiver
###############################################################################
class NeuralReceiverSIP(Layer):
    r"""
    A residual convolutional neural receiver.
      - An input Conv2D with self._num_conv_channels filters.
      - 5 ResidualBlocks, each operating at 2*self._num_conv_channels channels.
        (Kernel sizes & dilation rates are as defined by your table.)
      - An output Conv2D mapping to num_bits_per_symbol filters.

    Input:
      y : [batch, num_rx_antenna, num_ofdm_symbols, num_subcarriers], tf.complex
      no : [batch], tf.float32

    Output:
      [batch, num_ofdm_symbols, num_subcarriers, num_bits_per_symbol]
    """
    def __init__(self, num_conv_channels, num_bits_per_symbol, **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._num_bits_per_symbol = num_bits_per_symbol

    def build(self, input_shape):
        

        # Compute sip_pilots once based on the fixed dimensions from input_shape.
        # input_shape is [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers].
        tx_range = tf.range(1)#input_shape[1])         # Number of transmit antennas.
        ofdm_range = tf.range(14)#input_shape[2])         # Number of OFDM symbols.
        subcarrier_range = tf.range(72)#input_shape[3])   # Number of subcarriers.
        tx, ofdm, subcarrier = tf.meshgrid(tx_range, ofdm_range, subcarrier_range, indexing='ij')
        
        # For positions where (tx + ofdm + subcarrier) is even, use -1.0; otherwise, use +1.0.
        alternating_real = tf.where((tx + ofdm + subcarrier) % 2 == 0,
                                     tf.cast(-1.0, tf.float32),
                                     tf.cast(1.0, tf.float32))
        # Create an imaginary part filled with zeros.
        alternating_imag = tf.zeros_like(alternating_real)

        self._sip_pilots = tf.expand_dims(tf.complex(alternating_real, alternating_imag), axis=0)


        # 1) Input conv: uses self._num_conv_channels filters.
        self._input_conv = Conv2D(filters=self._num_conv_channels,
                                  kernel_size=(3,3),
                                  dilation_rate=(1,1),
                                  padding='same',
                                  activation=None)
        # 2) Residual Blocks: each will output 2*self._num_conv_channels channels.
        # Block 1: projects from self._num_conv_channels to 2*self._num_conv_channels.
        self._res_block_1 = ResidualBlock(in_channels=self._num_conv_channels,
                                          out_channels=2*self._num_conv_channels,
                                          kernel_size=(7,5),
                                          dilation_rate=(7,2))
        # Blocks 2-5: maintain 2*self._num_conv_channels channels.
        self._res_block_2 = ResidualBlock(in_channels=2*self._num_conv_channels,
                                          out_channels=2*self._num_conv_channels,
                                          kernel_size=(7,5),
                                          dilation_rate=(7,1))
        self._res_block_3 = ResidualBlock(in_channels=2*self._num_conv_channels,
                                          out_channels=2*self._num_conv_channels,
                                          kernel_size=(5,3),
                                          dilation_rate=(1,2))
        self._res_block_4 = ResidualBlock(in_channels=2*self._num_conv_channels,
                                          out_channels=2*self._num_conv_channels,
                                          kernel_size=(5,3),
                                          dilation_rate=(1,2))
        self._res_block_5 = ResidualBlock(in_channels=2*self._num_conv_channels,
                                          out_channels=2*self._num_conv_channels,
                                          kernel_size=(3,3),
                                          dilation_rate=(1,1))
        # 3) Output conv: maps to num_bits_per_symbol filters.
        self._output_conv = Conv2D(filters=self._num_bits_per_symbol,
                                   kernel_size=(1,1),
                                   dilation_rate=(1,1),
                                   padding='same',
                                   activation=None)

    def call(self, inputs):
        y, no = inputs
        # Convert noise variance to log10 scale.
        no = log10(no)
        # Rearrange y from [batch, num_rx_ant, sym, subc] to [batch, sym, subc, num_rx_ant].
        y = tf.transpose(y, [0, 2, 3, 1])

        # Expand no to match spatial dimensions and tile.
        no = insert_dims(no, 3, 1)
        no = tf.tile(no, [1, tf.shape(y)[1], tf.shape(y)[2], 1])

        pilots = tf.tile(self._sip_pilots, [tf.shape(y)[0], 1, 1, 1])

        pilots = tf.transpose(pilots, [0, 2, 3, 1])

        # Concatenate real and imaginary parts of y with noise.
        z = tf.concat([tf.math.real(y),
                       tf.math.imag(y),
                        tf.math.real(pilots),
                        tf.math.imag(pilots),
                       no], axis=-1)
        # Pass through the input conv and the residual blocks.
        z = self._input_conv(z)                        # [batch, sym, subc, num_conv_channels]
        z = self._res_block_1(z)                         # -> [batch, sym, subc, 2*num_conv_channels]
        z = self._res_block_2(z)
        z = self._res_block_3(z)
        z = self._res_block_4(z)
        z = self._res_block_5(z)
        z = self._output_conv(z)                         # [batch, sym, subc, num_bits_per_symbol]
        return z
    

import tensorflow as tf
from tensorflow.keras.layers import Layer, Conv1D, SeparableConv1D, BatchNormalization
from tensorflow.keras.activations import relu
from sionna.utils import log10, insert_dims

###############################################################################
# ResidualBlock1D - Base implementation for both time and frequency domains
###############################################################################
class ResidualBlock1D(Layer):
    r"""
    This Keras layer implements a 1D residual block:
       BN -> ReLU -> SeparableConv1D -> BN -> ReLU -> SeparableConv1D
    plus a skip connection.

    It supports an optional 1x1 projection on the skip path if the input
    channels differ from the output channels.

    Parameters:
      in_channels: Number of channels in the input tensor.
      out_channels: Number of channels produced by this block.
      kernel_size: Kernel size for the SeparableConv1D layers.
      dilation_rate: Dilation rate for the SeparableConv1D layers.

    Input shape:  [batch, sequence_length, in_channels]
    Output shape: [batch, sequence_length, out_channels]
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 dilation_rate=1,
                 **kwargs):
        super().__init__(**kwargs)
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._dilation_rate = dilation_rate

    def build(self, input_shape):
        # First BN -> ReLU -> SeparableConv1D
        self._bn_1 = BatchNormalization()
        self._num_conv_channelsonv_1 = SeparableConv1D(filters=self._out_channels,
                                       kernel_size=self._kernel_size,
                                       dilation_rate=self._dilation_rate,
                                       padding='same',
                                       activation=None)
        # Second BN -> ReLU -> SeparableConv1D
        self._bn_2 = BatchNormalization()
        self._num_conv_channelsonv_2 = SeparableConv1D(filters=self._out_channels,
                                       kernel_size=self._kernel_size,
                                       dilation_rate=self._dilation_rate,
                                       padding='same',
                                       activation=None)
        # If input channels differ from output channels, project via 1x1 conv.
        if self._in_channels != self._out_channels:
            self._skip_conv = Conv1D(filters=self._out_channels,
                                     kernel_size=1,
                                     padding='same',
                                     use_bias=False)
        else:
            self._skip_conv = None

    def call(self, inputs):
        z = self._bn_1(inputs)
        z = relu(z)
        z = self._num_conv_channelsonv_1(z)

        z = self._bn_2(z)
        z = relu(z)
        z = self._num_conv_channelsonv_2(z)

        # Apply projection on the skip path if needed.
        if self._skip_conv is not None:
            inputs = self._skip_conv(inputs)
        return z + inputs

###############################################################################
# NeuralPrecoder1D_Time - 1D CNN on OFDM Symbols (Time) dimension
###############################################################################
class NeuralPrecoder1D_Time(Layer):
    r"""
    A neural precoder with 1D convolutions operating on the OFDM symbols (time) dimension:
      - An input Conv1D with self._num_conv_channels filters.
      - A ResidualBlock1D that projects from self._num_conv_channels to 2*self._num_conv_channels.
      - A projection Conv1D that outputs 2*self._num_conv_channels filters.
      - 4 main ResidualBlocks1D operating at 2*self._num_conv_channels channels.
      - A final Conv1D that produces 2*num_filters channels (for real and imaginary parts).
      - A skip connection from the original x.

    Input:
      x : [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex

    Output:
      [batch, 1, num_ofdm_symbols, num_subcarriers], tf.complex
    """
    def __init__(self, num_conv_channels, num_filters, **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._num_filters = num_filters

    def build(self, input_shape):
        # Branch for x:
        # 1) Input conv: uses self._num_conv_channels filters.
        self._input_conv_x = Conv1D(filters=self._num_conv_channels,
                                   kernel_size=3,
                                   dilation_rate=1,
                                   padding='same',
                                   activation=None)
        # 2) Residual block for x: projects from self._num_conv_channels to 2*self._num_conv_channels.
        # Using kernel size 7 from original (7,5)
        self._res_block_x = ResidualBlock1D(in_channels=self._num_conv_channels,
                                           out_channels=2*self._num_conv_channels,
                                           kernel_size=7,
                                           dilation_rate=7)
        # 3) Projection conv: now outputs 2*self._num_conv_channels filters.
        self._projection_conv = Conv1D(filters=2*self._num_conv_channels,
                                      kernel_size=1,
                                      padding='same',
                                      activation=None)
        # 4) Four main residual blocks (maintaining 2*self._num_conv_channels).
        # Using kernel sizes from original first dimension (7,5) -> 7
        self._res_block_1 = ResidualBlock1D(in_channels=2*self._num_conv_channels,
                                           out_channels=2*self._num_conv_channels,
                                           kernel_size=7,
                                           dilation_rate=7)
        # Using kernel sizes from original first dimension (5,3) -> 5
        self._res_block_2 = ResidualBlock1D(in_channels=2*self._num_conv_channels,
                                           out_channels=2*self._num_conv_channels,
                                           kernel_size=5,
                                           dilation_rate=1)
        # Using kernel sizes from original first dimension (5,3) -> 5
        self._res_block_3 = ResidualBlock1D(in_channels=2*self._num_conv_channels,
                                           out_channels=2*self._num_conv_channels,
                                           kernel_size=5,
                                           dilation_rate=1)
        # Using kernel sizes from original first dimension (3,3) -> 3
        self._res_block_4 = ResidualBlock1D(in_channels=2*self._num_conv_channels,
                                           out_channels=2*self._num_conv_channels,
                                           kernel_size=3,
                                           dilation_rate=1)
        # 5) Final output conv: produces 2*num_filters channels (for real and imaginary parts).
        self._output_conv = Conv1D(filters=self._num_filters * 2,
                                  kernel_size=1,
                                  padding='same',
                                  activation=None)
        
    def apply_energy_preservation(self, z_complex, energy_input):
        """Apply energy preservation scaling to the output."""
        # Compute the energy of the processed signal
        energy_output = tf.reduce_mean(tf.abs(z_complex)**2, axis=[1,2,3,4], keepdims=True) + 1e-8
        
        # Compute scaling factor to preserve energy
        scaling_factor = tf.sqrt(energy_input / energy_output)
        
        # Scale the processed signal
        z_complex = z_complex * tf.cast(scaling_factor, z_complex.dtype)
        
        return z_complex
    
    def call(self, inputs):
        """
        Input:
          x : [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        """
        x = inputs  # [batch, tx_ant, sym, subc]
        # Calculate input energy for preservation
        energy_input = tf.reduce_mean(tf.abs(x)**2)

        # Get tensor dimensions
        batch_size = tf.shape(x)[0]
        tx_ant = tf.shape(x)[1]
        num_symbols = tf.shape(x)[2]
        num_subcarriers = tf.shape(x)[3]
        
        # Reshape for 1D convolution on OFDM symbols (time) dimension
        # We'll process each subcarrier and antenna independently
        
        # Transpose to [batch, tx_ant, subc, sym] to have symbols as the last dimension
        # except channel which will be our feature dimension
        x_transposed = tf.transpose(x, [0, 1, 3, 2])
        
        # Reshape to [batch*tx_ant*subc, sym, 1]
        x_reshaped = tf.reshape(x_transposed, [batch_size*tx_ant*num_subcarriers, num_symbols, 1])
        
        # Separate real and imaginary parts
        x_real = tf.math.real(x_reshaped)
        x_imag = tf.math.imag(x_reshaped)
        
        # Concatenate real and imaginary parts along the channel dimension
        x_in = tf.concat([x_real, x_imag], axis=-1)  # [batch*tx_ant*subc, sym, 2]
        
        # Process through 1D CNN network
        z = self._input_conv_x(x_in)                   # [batch*tx_ant*subc, sym, num_conv_channels]
        z = self._res_block_x(z)                        # -> [batch*tx_ant*subc, sym, 2*num_conv_channels]
        z = self._projection_conv(z)
        z = self._res_block_1(z)
        z = self._res_block_2(z)
        z = self._res_block_3(z)
        z = self._res_block_4(z)
        z = self._output_conv(z)                        # [batch*tx_ant*subc, sym, 2*num_filters]
        
        # Split channels into real and imaginary parts
        z_real = z[..., :self._num_filters]
        z_imag = z[..., self._num_filters:]
        
        # Convert back to complex
        z_complex = tf.complex(z_real, z_imag)
        
        # Add skip connection from original x
        skip_x = tf.complex(x_real, x_imag)
        z_complex = z_complex + skip_x
        
        # Reshape back to original dimensions
        z_complex = tf.reshape(z_complex, [batch_size, tx_ant, num_subcarriers, num_symbols])
        
        # Transpose back to original format [batch, tx_ant, sym, subc]
        z_complex = tf.transpose(z_complex, [0, 1, 3, 2])
        
        # Expand dimension for output format [batch, 1, sym, subc]
        z_complex = tf.expand_dims(z_complex, axis=1)
        
        # Apply energy preservation
        z_complex = self.apply_energy_preservation(z_complex, energy_input)
        
        return z_complex

###############################################################################
# NeuralPrecoder1D_Frequency - 1D CNN on Subcarriers (Frequency) dimension
###############################################################################
class NeuralPrecoder1D_Frequency(Layer):
    r"""
    A neural precoder with 1D convolutions operating on the Subcarriers (frequency) dimension:
      - An input Conv1D with self._num_conv_channels filters.
      - A ResidualBlock1D that projects from self._num_conv_channels to 2*self._num_conv_channels.
      - A projection Conv1D that outputs 2*self._num_conv_channels filters.
      - 4 main ResidualBlocks1D operating at 2*self._num_conv_channels channels.
      - A final Conv1D that produces 2*num_filters channels (for real and imaginary parts).
      - A skip connection from the original x.

    Input:
      x : [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex

    Output:
      [batch, 1, num_ofdm_symbols, num_subcarriers], tf.complex
    """
    def __init__(self, num_conv_channels, num_filters, **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._num_filters = num_filters

    def build(self, input_shape):
        # Branch for x:
        # 1) Input conv: uses self._num_conv_channels filters.
        self._input_conv_x = Conv1D(filters=self._num_conv_channels,
                                   kernel_size=3,
                                   dilation_rate=1,
                                   padding='same',
                                   activation=None)
        # 2) Residual block for x: projects from self._num_conv_channels to 2*self._num_conv_channels.
        # Using kernel size 5 from original (7,5)
        self._res_block_x = ResidualBlock1D(in_channels=self._num_conv_channels,
                                           out_channels=2*self._num_conv_channels,
                                           kernel_size=5,
                                           dilation_rate=2)
        # 3) Projection conv: now outputs 2*self._num_conv_channels filters.
        self._projection_conv = Conv1D(filters=2*self._num_conv_channels,
                                      kernel_size=1,
                                      padding='same',
                                      activation=None)
        # 4) Four main residual blocks (maintaining 2*self._num_conv_channels).
        # Using kernel sizes from original second dimension (7,5) -> 5
        self._res_block_1 = ResidualBlock1D(in_channels=2*self._num_conv_channels,
                                           out_channels=2*self._num_conv_channels,
                                           kernel_size=5,
                                           dilation_rate=1)
        # Using kernel sizes from original second dimension (5,3) -> 3
        self._res_block_2 = ResidualBlock1D(in_channels=2*self._num_conv_channels,
                                           out_channels=2*self._num_conv_channels,
                                           kernel_size=3,
                                           dilation_rate=2)
        # Using kernel sizes from original second dimension (5,3) -> 3
        self._res_block_3 = ResidualBlock1D(in_channels=2*self._num_conv_channels,
                                           out_channels=2*self._num_conv_channels,
                                           kernel_size=3,
                                           dilation_rate=2)
        # Using kernel sizes from original second dimension (3,3) -> 3
        self._res_block_4 = ResidualBlock1D(in_channels=2*self._num_conv_channels,
                                           out_channels=2*self._num_conv_channels,
                                           kernel_size=3,
                                           dilation_rate=1)
        # 5) Final output conv: produces 2*num_filters channels (for real and imaginary parts).
        self._output_conv = Conv1D(filters=self._num_filters * 2,
                                  kernel_size=1,
                                  padding='same',
                                  activation=None)
        
    def apply_energy_preservation(self, z_complex, energy_input):
        """Apply energy preservation scaling to the output."""
        # Compute the energy of the processed signal
        energy_output = tf.reduce_mean(tf.abs(z_complex)**2, axis=[1,2,3,4], keepdims=True) + 1e-8
        
        # Compute scaling factor to preserve energy
        scaling_factor = tf.sqrt(energy_input / energy_output)
        
        # Scale the processed signal
        z_complex = z_complex * tf.cast(scaling_factor, z_complex.dtype)
        
        return z_complex
    
    def call(self, inputs):
        """
        Input:
          x : [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        """
        x = inputs  # [batch, tx_ant, sym, subc]
        # Calculate input energy for preservation
        energy_input = tf.reduce_mean(tf.abs(x)**2)

        # Get tensor dimensions
        batch_size = tf.shape(x)[0]
        tx_ant = tf.shape(x)[1]
        num_symbols = tf.shape(x)[2]
        num_subcarriers = tf.shape(x)[3]
        
        # Reshape for 1D convolution on Subcarriers (frequency) dimension
        # We'll process each OFDM symbol and antenna independently
        
        # [batch, tx_ant, sym, subc] is already in the right order for subcarrier processing
        
        # Reshape to [batch*tx_ant*sym, subc, 1]
        x_reshaped = tf.reshape(x, [batch_size*tx_ant*num_symbols, num_subcarriers, 1])
        
        # Separate real and imaginary parts
        x_real = tf.math.real(x_reshaped)
        x_imag = tf.math.imag(x_reshaped)
        
        # Concatenate real and imaginary parts along the channel dimension
        x_in = tf.concat([x_real, x_imag], axis=-1)  # [batch*tx_ant*sym, subc, 2]
        
        # Process through 1D CNN network
        z = self._input_conv_x(x_in)                   # [batch*tx_ant*sym, subc, num_conv_channels]
        z = self._res_block_x(z)                        # -> [batch*tx_ant*sym, subc, 2*num_conv_channels]
        z = self._projection_conv(z)
        z = self._res_block_1(z)
        z = self._res_block_2(z)
        z = self._res_block_3(z)
        z = self._res_block_4(z)
        z = self._output_conv(z)                        # [batch*tx_ant*sym, subc, 2*num_filters]
        
        # Split channels into real and imaginary parts
        z_real = z[..., :self._num_filters]
        z_imag = z[..., self._num_filters:]
        
        # Convert back to complex
        z_complex = tf.complex(z_real, z_imag)
        
        # Add skip connection from original x
        skip_x = tf.complex(x_real, x_imag)
        z_complex = z_complex + skip_x
        
        # Reshape back to original dimensions
        z_complex = tf.reshape(z_complex, [batch_size, tx_ant, num_symbols, num_subcarriers])
        
        # Expand dimension for output format [batch, 1, sym, subc]
        z_complex = tf.expand_dims(z_complex, axis=1)
        
        # Apply energy preservation
        z_complex = self.apply_energy_preservation(z_complex, energy_input)
        
        return z_complex
    
    