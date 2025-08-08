import tensorflow as tf
from tensorflow.keras.layers import Layer, Conv2D, LayerNormalization, Dense, GlobalAveragePooling2D, Reshape, Add
from tensorflow.keras.activations import relu, gelu
from sionna.utils import BinarySource, ebnodb2no, sim_ber, insert_dims, flatten_last_dims, log10, expand_to_rank
import einops

def rearrange(x, pattern, **kwargs):
    """Simple wrapper for einops.rearrange for TensorFlow"""
    return einops.rearrange(x, pattern, **kwargs)

class EnhancedLayerNorm(Layer):
    """
    Enhanced layer normalization that compensates for single-axis normalization
    by adding feature rescaling and bias correction
    """
    def __init__(self, axis=-1, epsilon=1e-5):
        super().__init__()
        self.axis = axis
        self.epsilon = epsilon
        
    def build(self, input_shape):
        # Standard layernorm parameters
        self.gamma = self.add_weight(
            name="gamma",
            shape=input_shape[-1:],
            initializer="ones",
            trainable=True
        )
        self.beta = self.add_weight(
            name="beta",
            shape=input_shape[-1:],
            initializer="zeros",
            trainable=True
        )
        
        # Additional spatial feature scaling parameters
        spatial_shape = input_shape[-3:-1]  # Height, Width
        self.spatial_scale = self.add_weight(
            name="spatial_scale",
            shape=spatial_shape + (1,),  # [H, W, 1]
            initializer="ones",
            trainable=True
        )
        
    def call(self, x):
        # Standard layer normalization on channel dimension
        mean = tf.reduce_mean(x, axis=self.axis, keepdims=True)
        variance = tf.reduce_mean(tf.square(x - mean), axis=self.axis, keepdims=True)
        x_norm = (x - mean) / tf.sqrt(variance + self.epsilon)
        
        # Apply channel-wise scaling and bias
        x_norm = x_norm * self.gamma + self.beta
        
        # Apply spatial scaling to compensate for lack of spatial normalization
        x_norm = x_norm * self.spatial_scale
        
        return x_norm

class TimeFrequencyAttention(Layer):
    """
    Attention mechanism that explicitly models dependencies across both time and frequency domains.
    This helps handle ICI and ISI by capturing the interference patterns.
    """
    def __init__(self, dim, heads=4, dim_head=None, time_first=True):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head if dim_head is not None else dim // heads
        self.scale = self.dim_head ** -0.5
        self.time_first = time_first  # Process time dimension first for Doppler-dominated channels
        
        hidden_dim = self.dim_head * heads
        self.to_qkv = Conv2D(hidden_dim * 3, kernel_size=1, use_bias=False)
        self.to_out = Conv2D(dim, kernel_size=1)
        
        # Separate projections for time and frequency attention
        self.time_proj = Conv2D(hidden_dim, kernel_size=(3, 1), padding='same', groups=heads)
        self.freq_proj = Conv2D(hidden_dim, kernel_size=(1, 3), padding='same', groups=heads)
        
    def call(self, x):
        batch, height, width, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3]
        
        # First process along time or frequency dimension based on channel characteristics
        if self.time_first:
            # Process time dimension first (better for Doppler-dominated channels)
            x_time = self.time_proj(x)
            x_time = gelu(x_time)
            x_freq = self.freq_proj(x_time)
            x_enhanced = gelu(x_freq)
        else:
            # Process frequency dimension first (better for delay-dominated channels)
            x_freq = self.freq_proj(x)
            x_freq = gelu(x_freq)
            x_time = self.time_proj(x_freq)
            x_enhanced = gelu(x_time)
        
        # Standard attention mechanism
        qkv = self.to_qkv(x_enhanced)
        qkv = tf.reshape(qkv, [batch, height, width, 3, self.heads, self.dim_head])
        q, k, v = tf.unstack(qkv, axis=3)
        
        # Apply scaling to queries
        q = q * self.scale
        
        # Flatten spatial dimensions for matrix multiplication
        q_flat = tf.reshape(q, [batch, height * width, self.heads, self.dim_head])
        k_flat = tf.reshape(k, [batch, height * width, self.heads, self.dim_head])
        v_flat = tf.reshape(v, [batch, height * width, self.heads, self.dim_head])
        
        # Transpose for attention calculation
        q_flat = tf.transpose(q_flat, [0, 2, 1, 3])  # [batch, heads, time*freq, dim_head]
        k_flat = tf.transpose(k_flat, [0, 2, 1, 3])  # [batch, heads, time*freq, dim_head]
        v_flat = tf.transpose(v_flat, [0, 2, 1, 3])  # [batch, heads, time*freq, dim_head]
        
        # Calculate attention scores
        attn = tf.matmul(q_flat, tf.transpose(k_flat, [0, 1, 3, 2]))  # [batch, heads, time*freq, time*freq]
        
        # Apply softmax
        attn = tf.nn.softmax(attn, axis=-1)
        
        # Apply attention to values
        out = tf.matmul(attn, v_flat)  # [batch, heads, time*freq, dim_head]
        
        # Reshape back to original format
        out = tf.transpose(out, [0, 2, 1, 3])  # [batch, time*freq, heads, dim_head]
        out = tf.reshape(out, [batch, height, width, self.heads * self.dim_head])
        
        # Final projection
        return self.to_out(out)

class LinearAttention(Layer):
    """Linear attention mechanism with O(N) complexity instead of O(N²)"""
    def __init__(self, dim, heads=4, dim_head=None):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head if dim_head is not None else dim // heads
        self.scale = self.dim_head ** -0.5
        
        hidden_dim = self.dim_head * heads
        self.to_qkv = Conv2D(hidden_dim * 3, kernel_size=1, use_bias=False)
        self.to_out = Conv2D(dim, kernel_size=1)
        
    def call(self, x):
        # x shape: [batch, H, W, C]
        batch, height, width, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3]
        
        # Generate q, k, v projections
        qkv = self.to_qkv(x)
        qkv = tf.reshape(qkv, [batch, height, width, 3, self.heads, self.dim_head])
        q, k, v = tf.unstack(qkv, axis=3)
        
        # Apply scaling to queries
        q = q * self.scale
        
        # Apply softmax to keys - softmax normalized keys
        k = tf.nn.softmax(k, axis=2)
        
        # Efficient attention calculation
        context = tf.einsum('bhwdn,bhwem->bhwdme', k, v)
        
        # Apply context to queries
        out = tf.einsum('bhwdme,bhwdn->bhwem', context, q)
        
        # Reshape back to original format
        out = tf.reshape(out, [batch, height, width, self.heads * self.dim_head])
        
        # Project back to original dimension
        return self.to_out(out)

class DiversityEncoding(Layer):
    """
    Explicitly encodes information across multiple subcarriers to provide frequency diversity.
    This helps handle frequency-selective fading by ensuring information is spread across
    the frequency domain.
    """
    def __init__(self, channels, diversity_factor=4):
        super().__init__()
        self.channels = channels
        self.diversity_factor = diversity_factor
        
    def build(self, input_shape):
        # Get correct dimensions from input shape
        self.freq_dim = input_shape[-2]
        self.channel_dim = input_shape[-1]
        
        # Spreading matrix - adjust shape for correct multiplication
        self.spreading_weights = self.add_weight(
            name="spreading_weights",
            shape=(1, 1, self.channel_dim, self.diversity_factor),  # [1, 1, C, D]
            initializer="glorot_uniform",
            trainable=True
        )
        
        # Projection back to original dimension
        self.condense_conv = Conv2D(
            filters=self.channels,
            kernel_size=1,
            padding='same'
        )
        
    def call(self, x):
        # x shape: [batch, T, F, C]
        batch = tf.shape(x)[0]
        time = tf.shape(x)[1]
        freq = tf.shape(x)[2]
        channels = tf.shape(x)[3]
        
        # Reshape for spreading operation
        x_reshaped = tf.reshape(x, [batch * time * freq, channels])
        x_reshaped = tf.expand_dims(x_reshaped, axis=1)  # [batch*T*F, 1, C]
        
        # Apply frequency spreading using learned weights
        # Reshape spreading weights for compatibility
        weights_reshaped = tf.squeeze(self.spreading_weights, [0, 1])  # [C, D]
        x_spread = tf.matmul(x_reshaped, weights_reshaped)  # [batch*T*F, 1, D]
        
        # Reshape back to 4D
        x_spread = tf.reshape(x_spread, [batch, time, freq, self.diversity_factor])
        
        # Apply 1x1 convolution to mix
        x_diverse = self.condense_conv(x_spread)
        
        # Residual connection to maintain original information
        return x + x_diverse


class ICICancellationModule(Layer):
    """
    Specialized module to cancel out inter-carrier interference based on learned patterns.
    Uses neighboring subcarrier information to estimate and remove interference.
    """
    def __init__(self, dim, neighbor_size=3):
        super().__init__()
        self.dim = dim
        self.neighbor_size = neighbor_size
        
    def build(self, input_shape):
        # Neighbor feature extraction
        self.neighbor_conv = Conv2D(
            filters=self.dim,
            kernel_size=(1, self.neighbor_size * 2 + 1),
            padding='same',
            activation=gelu
        )
        
        # ICI estimation
        self.ici_estimator = Conv2D(
            filters=self.dim,
            kernel_size=3,
            padding='same',
            activation=None
        )
        
        # Final adjustment
        self.output_adj = Conv2D(
            filters=self.dim,
            kernel_size=1,
            padding='same',
            activation=None
        )
        
    def call(self, x):
        # Extract features from neighboring subcarriers
        neighbor_features = self.neighbor_conv(x)
        
        # Estimate ICI contribution
        ici_estimate = self.ici_estimator(neighbor_features)
        
        # Subtract ICI estimate and adjust
        x_corrected = x - ici_estimate
        return self.output_adj(x_corrected)

class EnhancedResidualBlock(Layer):
    """
    Enhanced residual block with explicit temporal modeling and frequency diversity.
    Progressive kernel sizes and dilation rates increase the receptive field for better
    handling of ICI and ISI.
    """
    def __init__(self, num_conv_channels, block_index=0, reduction_factor=4, **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._inner_channels = max(1, num_conv_channels // reduction_factor)
        
        # Progressive kernel size and dilation rate
        self._kernel_size = min(3 + block_index, 7)
        self._dilation_rate = min(1 + block_index, 4)
        
    def build(self, input_shape):
        # Enhanced layer normalization
        self._layer_norm = EnhancedLayerNorm(axis=-1)
        
        # Bottleneck architecture
        self._conv_down = Conv2D(filters=self._inner_channels,
                                kernel_size=1,
                                padding='same',
                                activation=None)
        
        # Temporal convolution (across OFDM symbols)
        self._conv_temporal = Conv2D(filters=self._inner_channels,
                                    kernel_size=(self._kernel_size, 1),
                                    dilation_rate=(self._dilation_rate, 1),
                                    padding='same',
                                    activation=None)
        
        # Frequency convolution (across subcarriers)
        self._conv_frequency = Conv2D(filters=self._inner_channels,
                                     kernel_size=(1, self._kernel_size),
                                     dilation_rate=(1, self._dilation_rate),
                                     padding='same',
                                     activation=None)
        
        # Main spatial convolution
        self._conv_spatial = Conv2D(filters=self._inner_channels,
                                   kernel_size=self._kernel_size,
                                   dilation_rate=self._dilation_rate,
                                   padding='same',
                                   groups=1,
                                   activation=None)
        
        # Additional 1x1 conv to mix features
        self._conv_mix = Conv2D(filters=self._inner_channels,
                               kernel_size=1,
                               padding='same',
                               activation=None)
        
        # Output projection
        self._conv_up = Conv2D(filters=self._num_conv_channels,
                              kernel_size=1,
                              padding='same',
                              activation=None)
        
        # Feature modulation parameters
        self._feature_scale = self.add_weight(
            name="feature_scale",
            shape=(1, 1, 1, self._num_conv_channels),
            initializer="ones",
            trainable=True
        )
        
        # Diversity encoding for frequency robustness
        self._diversity = DiversityEncoding(self._inner_channels)
        
    def call(self, inputs):
        # Normalize with enhanced layer norm
        z = self._layer_norm(inputs)
        z = gelu(z)
        
        # Bottleneck forward pass
        z = self._conv_down(z)
        z = gelu(z)
        
        # Process time dimension for Doppler resilience
        z_time = self._conv_temporal(z)
        z_time = gelu(z_time)
        
        # Process frequency dimension for ICI resilience
        z_freq = self._conv_frequency(z_time)
        z_freq = gelu(z_freq)
        
        # Apply full spatial convolution
        z_spatial = self._conv_spatial(z_freq)
        z_spatial = gelu(z_spatial)
        
        # Apply diversity encoding for frequency resilience
        z_diverse = self._diversity(z_spatial)
        
        # Mix features
        z = self._conv_mix(z_diverse)
        z = gelu(z)
        
        # Upsample channels
        z = self._conv_up(z)
        
        # Apply feature modulation
        z = z * self._feature_scale
        
        # Skip connection
        return inputs + z

class NeuralPrecoderAttn(Layer):
    """
    Enhanced neural precoder with improved resilience to ICI and multipath fading.
    Implements explicit diversity encoding and channel-adaptive processing.
    """
    def __init__(self, num_conv_channels, num_filters, quantize=None, **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._num_filters = num_filters

    def build(self, input_shape):
        # Input projection
        self._input_conv = Conv2D(filters=self._num_conv_channels,
                                 kernel_size=3,
                                 padding='same',
                                 activation=None)
        
        # Time-frequency attention for joint modeling of both domains
        self._tf_attention = TimeFrequencyAttention(dim=self._num_conv_channels)
        
        # Linear attention modules for efficient global context
        self._attention1 = LinearAttention(dim=self._num_conv_channels)
        self._attention2 = LinearAttention(dim=self._num_conv_channels)
        
        # Enhanced residual blocks with progressive receptive field
        self._res_blocks = [
            EnhancedResidualBlock(self._num_conv_channels, block_index=i) 
            for i in range(6)
        ]
        
        # Diversity encoding for frequency resilience
        self._diversity_encoder = DiversityEncoding(self._num_conv_channels)
        
        # Multi-scale context aggregation
        self._pool_branches = []
        for pool_size in [2, 4]:
            self._pool_branches.append(tf.keras.layers.AveragePooling2D(
                pool_size=pool_size, strides=1, padding='same'))
                
        # Branch fusion
        self._fusion_conv = Conv2D(filters=self._num_conv_channels,
                                  kernel_size=1,
                                  padding='same',
                                  activation=None)
        
        # Output projection
        self._output_conv = Conv2D(filters=self._num_filters*2,  # Real and Imaginary
                                  kernel_size=3,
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

    def apply_ste_qam_quantization(self, x_complex):
        """
        Apply QAM quantization with straight-through estimation for gradients.
        """
        # Get the constellation points from Sionna
        if not hasattr(self, '_constellation_points'):
            from sionna.mapping import Constellation
            constellation = Constellation("qam", self.qam_order)
            self._constellation_points = constellation.points
        
        # Forward pass: Find nearest constellation point (hard quantization)
        @tf.custom_gradient
        def quantize_with_straight_through(x):
            # Find closest constellation point
            x_reshaped = tf.reshape(x, [-1])
            
            # Find nearest neighbor in the constellation
            points = self._constellation_points
            distances = tf.abs(tf.expand_dims(x_reshaped, 1) - tf.expand_dims(points, 0))
            indices = tf.argmin(distances, axis=1)
            quantized = tf.gather(points, indices)
            quantized = tf.reshape(quantized, tf.shape(x))
            
            # Define custom gradient
            def grad(dy):
                # Straight-through estimator: pass gradient through unchanged
                return dy
            
            return quantized, grad
        
        return quantize_with_straight_through(x_complex)

    def call(self, inputs):
        # Handle both single input and [input, channel_info] formats
        if isinstance(inputs, list) and len(inputs) > 1:
            x, channel_info = inputs[0], inputs[1]
            has_channel_info = True
        else:
            x = inputs
            has_channel_info = False
        energy_input = tf.reduce_mean(tf.abs(x)**2)

        # Move antenna dimension to channel position
        x = tf.transpose(x, [0, 2, 3, 1])  # [batch, time, freq, antennas]
        
        # Prepare input features
        x_real, x_imag = tf.math.real(x), tf.math.imag(x)
        x_cat = tf.concat([x_real, x_imag], axis=-1)
        
        # Process input
        z = self._input_conv(x_cat)
        
        # Apply time-frequency attention for joint modeling
        z = z + self._tf_attention(z)
        
        # Apply first attention for global context
        z = z + self._attention1(z)
        
        # Apply diversity encoding for frequency robustness
        z = self._diversity_encoder(z)
        
        # Apply enhanced residual blocks
        for i, block in enumerate(self._res_blocks):
            z = block(z)
            
            # Apply second attention in the middle
            if i == 3:
                z = z + self._attention2(z)
        
        # Apply multi-scale context aggregation
        pooled_features = [z]
        for pool_layer in self._pool_branches:
            pooled = pool_layer(z)
            pooled_features.append(pooled)
        
        # Combine multi-scale features
        z_multi = tf.concat(pooled_features, axis=-1)
        z = z + self._fusion_conv(z_multi)
        
        # Output projection
        z = self._output_conv(z)
        
        # Split and reconstruct complex output
        z_real = z[..., :self._num_filters]
        z_imag = z[..., self._num_filters:]
        z_complex = tf.complex(z_real, z_imag)
        
        # Add skip connection for residual learning
        skip_x = tf.complex(x_real, x_imag)
        z_complex = z_complex + skip_x
        
        # Reshape to match expected output format
        z_complex = tf.transpose(z_complex, [0, 3, 1, 2])
        z_complex = tf.expand_dims(z_complex, axis=1)
        
        z_complex = self.apply_energy_preservation(z_complex, energy_input)
        return z_complex

class NeuralReceiverAttn(Layer):
    """
    Enhanced neural receiver with improved resilience to ICI and ISI.
    Implements explicit ICI cancellation and adaptive equalization.
    """
    def __init__(self, num_conv_channels, num_bits_per_symbol, **kwargs):
        super().__init__()
        self._num_conv_channels = num_conv_channels
        self._num_bits_per_symbol = num_bits_per_symbol

    def build(self, input_shape):
        # Input projection
        self._input_conv = Conv2D(filters=self._num_conv_channels,
                                kernel_size=3,
                                padding='same',
                                activation=None)
        
        # Time-frequency attention for joint domain modeling
        self._tf_attention = TimeFrequencyAttention(dim=self._num_conv_channels)
        
        # Linear attention modules
        self._attention1 = LinearAttention(dim=self._num_conv_channels)
        self._attention2 = LinearAttention(dim=self._num_conv_channels)
        
        # ICI cancellation module
        self._ici_cancellation = ICICancellationModule(dim=self._num_conv_channels)
        
        # Enhanced residual blocks with progressive receptive field
        self._res_blocks = [
            EnhancedResidualBlock(self._num_conv_channels, block_index=i) 
            for i in range(6)
        ]
        
        # Add spatial pyramid pooling to capture multi-scale information
        self._pool_branches = []
        for pool_size in [2, 4]:
            self._pool_branches.append(tf.keras.layers.AveragePooling2D(
                pool_size=pool_size, strides=1, padding='same'))
        
        # Branch fusion
        self._fusion_conv = Conv2D(filters=self._num_conv_channels,
                                  kernel_size=1,
                                  padding='same',
                                  activation=None)
                                  
        # Output projection
        self._output_conv = Conv2D(filters=self._num_bits_per_symbol,
                                 kernel_size=3,
                                 padding='same',
                                 activation=None)

    def call(self, inputs):
        y, no = inputs

        # Log-scale noise power
        no = log10(no)
        
        # Process inputs: stack real/imag components
        y = tf.transpose(y, [0, 2, 3, 1])  # [batch, time, freq, antennas]
        no = insert_dims(no, 3, 1)
        no = tf.tile(no, [1, y.shape[1], y.shape[2], 1])
        
        # Concatenate real, imaginary and noise
        z = tf.concat([tf.math.real(y),
                      tf.math.imag(y),
                      no], axis=-1)
                      
        # Initial convolution
        z = self._input_conv(z)
        
        # Apply time-frequency attention
        z = z + self._tf_attention(z)
        
        # Apply initial attention
        z = z + self._attention1(z)
        
        # Apply ICI cancellation
        z = self._ici_cancellation(z)
        
        # Apply enhanced residual blocks
        for i, block in enumerate(self._res_blocks):
            z = block(z)
            
            # Apply secondary attention in the middle of the network
            if i == 2:
                z = z + self._attention2(z)
        
        # Apply spatial pyramid pooling to capture multi-scale context
        pooled_features = [z]
        for pool_layer in self._pool_branches:
            pooled = pool_layer(z)
            pooled_features.append(pooled)
        
        # Combine multi-scale features
        z_multi = tf.concat(pooled_features, axis=-1)
        z = z + self._fusion_conv(z_multi)
        
        # Final projection to LLRs
        z = self._output_conv(z)

        return z