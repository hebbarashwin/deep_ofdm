import tensorflow as tf
from tensorflow.keras.layers import Layer, Conv1D, Conv2D, LayerNormalization
from tensorflow.nn import relu

import sionna
from sionna.utils import insert_dims, log10

class ResidualBlock(Layer):
    r"""
    This Keras layer implements a convolutional residual block made of two convolutional layers with ReLU activation, layer normalization, and a skip connection.
    The number of convolutional channels of the input must match the number of kernels of the convolutional layers ``num_conv_channel`` for the skip connection to work.
    Input
    ------
    : [batch size, num time samples, num subcarriers, num_conv_channel], tf.float
        Input of the layer

    Output
    -------
    : [batch size, num time samples, num subcarriers, num_conv_channel], tf.float
        Output of the layer
    """
    def __init__(self, num_conv_channels, kernel_size=3, norm_type='full', **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._kernel_size = kernel_size
        self._norm_type = norm_type

    def build(self, input_shape):
        # Layer normalization is done over the last three dimensions: time, frequency, conv 'channels'
        if self._norm_type == 'full':
            self._layer_norm_1 = LayerNormalization(axis=(-1, -2, -3))
        elif self._norm_type == 'channel':
            self._layer_norm_1 = LayerNormalization(axis=(-1))
        self._conv_1 = Conv2D(filters=self._num_conv_channels,
                            kernel_size=[self._kernel_size, self._kernel_size],
                            padding='same',
                            activation=None)
        if self._norm_type == 'full':
            self._layer_norm_2 = LayerNormalization(axis=(-1, -2, -3))
        elif self._norm_type == 'channel':
            self._layer_norm_2 = LayerNormalization(axis=(-1))
        self._conv_2 = Conv2D(filters=self._num_conv_channels,
                            kernel_size=[self._kernel_size, self._kernel_size],
                            padding='same',
                            activation=None)

    def call(self, inputs):
        z = self._layer_norm_1(inputs)
        z = relu(z)
        z = self._conv_1(z)
        z = self._layer_norm_2(z)
        z = relu(z)
        z = self._conv_2(z)  # [batch size, num time samples, num subcarriers, num_channels]
        z = z + inputs  # Skip connection
        return z
    
class BaseNeuralReceiver(Layer):
    r"""
    Base Keras layer implementing a residual convolutional neural receiver.

    This base class provides the common architecture and functionality for neural receivers.
    Derived classes should implement the specific `call` method.

    Parameters
    ----------
    num_conv_channels : int
        Number of convolutional channels used in the network.
    num_bits_per_symbol : int
        Number of bits per symbol for the output.
    num_layers : int, optional
        Number of residual blocks, default is 4.
    kernel_size : int, optional
        Size of the convolutional kernels, default is 3.
    norm_type : str, optional
        Type of normalization to use, either 'full' or 'channel', default is 'full'.
    """
    def __init__(self, num_conv_channels, num_bits_per_symbol, num_layers=4, kernel_size=3, norm_type='full', **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._num_bits_per_symbol = num_bits_per_symbol
        self._num_layers = num_layers        
        self._kernel_size = kernel_size    
        self._norm_type = norm_type

    def build(self, input_shape):
        # Input convolution
        self._input_conv = Conv2D(filters=self._num_conv_channels,
                                kernel_size=[self._kernel_size, self._kernel_size],
                                padding='same',
                                activation=None)
        # Residual blocks
        self._res_blocks = [
            ResidualBlock(self._num_conv_channels, norm_type=self._norm_type)
            for _ in range(self._num_layers)
        ]
        # Output conv
        self._output_conv = Conv2D(filters=self._num_bits_per_symbol,
                                kernel_size=[self._kernel_size, self._kernel_size],
                                padding='same',
                                activation=None)

    def process_network(self, z):
        """Common processing path through the network."""
        # Input conv
        z = self._input_conv(z)
        # Residual blocks
        for block in self._res_blocks:
            z = block(z)
        # Output conv
        z = self._output_conv(z)
        return z

    def call(self, inputs):
        """
        Process the inputs through the neural network.
        
        Must be implemented by derived classes.
        """
        raise NotImplementedError("Subclasses must implement this method")


class BaseNeuralPrecoder(Layer):
    r"""
    Base Keras layer implementing a neural precoder-based channel estimator.

    This base class provides the common architecture and functionality for neural precoders.
    Derived classes should implement the specific branch processing and call method.

    Parameters
    ----------
    num_conv_channels : int
        Number of convolutional channels used in the network.
    num_filters : int
        Number of filters for the output.
    num_layers : int, optional
        Number of residual blocks, default is 4.
    kernel_size : int, optional
        Size of the convolutional kernels, default is 3.
    norm_type : str, optional
        Type of normalization to use, either 'full' or 'channel', default is 'full'.
    """
    def __init__(self, num_conv_channels, num_filters, num_layers=4, kernel_size=3, norm_type='full', **kwargs):
        super().__init__(**kwargs)
        self._num_conv_channels = num_conv_channels
        self._num_filters = num_filters
        self._num_layers = num_layers        
        self._kernel_size = kernel_size     
        self._norm_type = norm_type

    def build(self, input_shape):
        # Basic branch for x input processing
        self._input_conv_x = Conv2D(filters=self._num_conv_channels,
                                    kernel_size=[self._kernel_size, self._kernel_size],
                                    padding='same',
                                    activation=None)
        self._res_block_x = ResidualBlock(self._num_conv_channels, norm_type=self._norm_type)

        # Projection layer for concatenated channels
        self._projection_conv = Conv2D(filters=self._num_conv_channels,
                                    kernel_size=1,
                                    padding='same',
                                    activation=None)

        # Common residual blocks
        self._res_blocks = [
            ResidualBlock(self._num_conv_channels, norm_type=self._norm_type)
            for _ in range(self._num_layers)
        ]

        # Output convolution
        self._output_conv = Conv2D(filters=self._num_filters*2,  # Real and Imaginary parts
                                kernel_size=[self._kernel_size, self._kernel_size],
                                padding='same',
                                activation=None)

    def process_branch(self, input_data, conv_layer, res_block):
        """Process a single input branch through its conv and residual block."""
        input_processed = conv_layer(input_data)
        input_processed = res_block(input_processed)
        return input_processed

    def process_main_network(self, z):
        """Common processing path through the main network."""
        # Projection layer
        z = self._projection_conv(z)
        
        # Residual blocks
        for block in self._res_blocks:
            z = block(z)
            
        # Output conv
        z = self._output_conv(z)
        return z
        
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
        Process the inputs through the neural network.
        
        Must be implemented by derived classes.
        """
        raise NotImplementedError("Subclasses must implement this method")


class NeuralReceiverOld(BaseNeuralReceiver):
    r"""
    Keras layer implementing a residual convolutional neural receiver.

    This neural receiver is fed with the post-DFT received samples, forming a resource grid of size num_of_symbols x fft_size, and computes LLRs on the transmitted coded bits.
    These LLRs can then be fed to an outer decoder to reconstruct the information bits.

    As the neural receiver is fed with the entire resource grid, including the guard bands and pilots, it also computes LLRs for these resource elements.
    They must be discarded to only keep the LLRs corresponding to the data-carrying resource elements.

    Input
    ------
    y : [batch size, num rx antenna, num ofdm symbols, num subcarriers], tf.complex
        Received post-DFT samples.

    no : [batch size], tf.float32
        Noise variance. At training, a different noise variance value is sampled for each batch example.

    Output
    -------
    : [batch size, num ofdm symbols, num subcarriers, num_bits_per_symbol]
        LLRs on the transmitted bits.
        LLRs computed for resource elements not carrying data (pilots, guard bands...) must be discarded.
    """
    def call(self, inputs):
        y, no = inputs

        # Feeding the noise power in log10 scale helps with the performance
        no = log10(no)

        # Stacking the real and imaginary components of the different antennas along the 'channel' dimension
        y = tf.transpose(y, [0, 2, 3, 1])  # Putting antenna dimension last
        no = insert_dims(no, 3, 1)
        no = tf.tile(no, [1, y.shape[1], y.shape[2], 1])
        # z : [batch size, num ofdm symbols, num subcarriers, 2*num rx antenna + 1]
        z = tf.concat([tf.math.real(y),
                    tf.math.imag(y),
                    no], axis=-1)
                    
        # Process through the network
        z = self.process_network(z)

        return z


class NeuralReceiverCSI(BaseNeuralReceiver):
    r"""
    Keras layer implementing a residual convolutional neural receiver with CSI.

    This neural receiver is fed with the post-DFT received samples and channel state information, 
    forming a resource grid of size num_of_symbols x fft_size, and computes LLRs on the transmitted coded bits.
    These LLRs can then be fed to an outer decoder to reconstruct the information bits.

    As the neural receiver is fed with the entire resource grid, including the guard bands and pilots, it also computes LLRs for these resource elements.
    They must be discarded to only keep the LLRs corresponding to the data-carrying resource elements.

    Input
    ------
    y : [batch size, num rx antenna, num ofdm symbols, num subcarriers], tf.complex
        Received post-DFT samples.
        
    h : [batch size, num rx antenna, num ofdm symbols, num subcarriers], tf.complex
        Channel state information.

    no : [batch size], tf.float32
        Noise variance. At training, a different noise variance value is sampled for each batch example.

    Output
    -------
    : [batch size, num ofdm symbols, num subcarriers, num_bits_per_symbol]
        LLRs on the transmitted bits.
        LLRs computed for resource elements not carrying data (pilots, guard bands...) must be discarded.
    """
    def call(self, inputs):
        y, h, no = inputs

        # Feeding the noise power in log10 scale helps with the performance
        no = log10(no)

        # Stacking the real and imaginary components of the different antennas along the 'channel' dimension
        y = tf.transpose(y, [0, 2, 3, 1])  # Putting antenna dimension last
        h = tf.transpose(h, [0, 2, 3, 1])
        no = insert_dims(no, 3, 1)
        no = tf.tile(no, [1, y.shape[1], y.shape[2], 1])
        # z : [batch size, num ofdm symbols, num subcarriers, 2*num rx antenna + 1]
        z = tf.concat([tf.math.real(y),
                    tf.math.imag(y),
                    tf.math.real(h),
                    tf.math.imag(h),
                    no], axis=-1)
                    
        # Process through the network
        z = self.process_network(z)

        return z


class NeuralPrecoderOld(BaseNeuralPrecoder):
    r"""
    Keras layer implementing a neural precoder-based channel estimator.

    Input:
    ------
    x : [batch size, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        Transmitted precoded symbols.

    Output:
    -------
    : [batch size, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        Estimated channel (with skip connection from `x`).
    """
    def call(self, inputs):
        """
        inputs: x
            Each has shape [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        """
        x = inputs
        
        # Compute the input energy
        energy_input = tf.reduce_mean(tf.abs(x)**2)

        # Move antenna dimension last: [batch, num_ofdm_symbols, num_subcarriers, num_tx_ant]
        x = tf.transpose(x, [0, 2, 3, 1])

        # Separate real and imaginary parts
        x_real, x_imag = tf.math.real(x), tf.math.imag(x)

        # Process x in its own branch
        x_in = tf.concat([x_real, x_imag], axis=-1)
        x_in = self.process_branch(x_in, self._input_conv_x, self._res_block_x)

        # Use the processed x directly as z
        z = x_in

        # Process through the main network
        z = self.process_main_network(z)

        # Split back into real and imaginary parts
        z_real = z[..., 0:self._num_filters]
        z_imag = z[..., self._num_filters:]
        z_complex = tf.complex(z_real, z_imag)

        # Skip connection from the original 'x' to the final output
        skip_x = tf.complex(x_real, x_imag)
        z_complex = z_complex + skip_x

        # Transpose back to original shape
        z_complex = tf.transpose(z_complex, [0, 3, 1, 2])
        z_complex = tf.expand_dims(z_complex, axis=1)
        
        # Apply energy preservation
        z_complex = self.apply_energy_preservation(z_complex, energy_input)
        
        return z_complex


class NeuralPrecoderCSIOld(BaseNeuralPrecoder):
    r"""
    Keras layer implementing a neural precoder-based channel estimator with CSI.

    Input:
    ------
    x : [batch size, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        Transmitted precoded symbols.

    side_info : [batch size, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        Additional side information with the same shape as `x`.

    Output:
    -------
    : [batch size, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        Estimated channel (with skip connection from `x`).
    """
    def build(self, input_shape):
        super().build(input_shape)
        
        # Additional branch for side_info
        self._input_conv_side = Conv2D(filters=self._num_conv_channels,
                                    kernel_size=[self._kernel_size, self._kernel_size],
                                    padding='same',
                                    activation=None)
        self._res_block_side = ResidualBlock(self._num_conv_channels, norm_type=self._norm_type)

    def call(self, inputs):
        """
        inputs: tuple of (x, side_info)
            Each has shape [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        """
        x, side_info = inputs

        # Move antenna dimension last: [batch, num_ofdm_symbols, num_subcarriers, num_tx_ant]
        x = tf.transpose(x, [0, 2, 3, 1])
        side_info = tf.transpose(side_info, [0, 2, 3, 1])
        
        # Compute the input energy
        energy_input = tf.reduce_mean(tf.abs(x)**2)

        # Separate real and imaginary parts
        x_real, x_imag = tf.math.real(x), tf.math.imag(x)
        side_real, side_imag = tf.math.real(side_info), tf.math.imag(side_info)

        # Process x in its own branch
        x_in = tf.concat([x_real, x_imag], axis=-1)
        x_in = self.process_branch(x_in, self._input_conv_x, self._res_block_x)

        # Process side_info in its own branch
        side_in = tf.concat([side_real, side_imag], axis=-1)
        side_in = self.process_branch(side_in, self._input_conv_side, self._res_block_side)

        # Concatenate the processed outputs
        z = tf.concat([x_in, side_in], axis=-1)

        # Process through the main network
        z = self.process_main_network(z)

        # Split back into real and imaginary parts
        z_real = z[..., 0:self._num_filters]
        z_imag = z[..., self._num_filters:]
        z_complex = tf.complex(z_real, z_imag)

        # Skip connection from the original 'x' to the final output
        skip_x = tf.complex(x_real, x_imag)
        z_complex = z_complex + skip_x

        # Transpose back to original shape
        z_complex = tf.transpose(z_complex, [0, 3, 1, 2])
        z_complex = tf.expand_dims(z_complex, axis=1)
        
        # Apply energy preservation
        z_complex = self.apply_energy_preservation(z_complex, energy_input)
        
        return z_complex


class NeuralPrecoderCSIDelay_w_SideInfo(BaseNeuralPrecoder):
    r"""
    Keras layer implementing a neural precoder-based channel estimator with CSI, delay info, and side info.

    Input:
    ------
    x : [batch size, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        Transmitted precoded symbols.

    delay_info : [batch size, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        Delay-related side information (or any other context).

    side_info : [batch size, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        Additional side information with the same shape as `x`.

    Output:
    -------
    : [batch size, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        Estimated channel (with skip connection from `x`).
    """
    def build(self, input_shape):
        super().build(input_shape)
        
        # Additional branches for delay_info and side_info
        self._input_conv_delay = Conv2D(filters=self._num_conv_channels,
                                        kernel_size=[self._kernel_size, self._kernel_size],
                                        padding='same',
                                        activation=None)
        self._res_block_delay = ResidualBlock(self._num_conv_channels, norm_type=self._norm_type)
        
        self._input_conv_side = Conv2D(filters=self._num_conv_channels,
                                    kernel_size=[self._kernel_size, self._kernel_size],
                                    padding='same',
                                    activation=None)
        self._res_block_side = ResidualBlock(self._num_conv_channels, norm_type=self._norm_type)

    def call(self, inputs):
        """
        inputs: tuple of (x, delay_info, side_info)
            Each has shape [batch, num_tx_ant, num_ofdm_symbols, num_subcarriers], tf.complex
        """
        x, delay_info, side_info = inputs

        # Move antenna dimension last: [batch, num_ofdm_symbols, num_subcarriers, num_tx_ant]
        x = tf.transpose(x, [0, 2, 3, 1])
        delay_info = tf.transpose(delay_info, [0, 2, 3, 1])
        side_info = tf.transpose(side_info, [0, 2, 3, 1])

        # Compute the input energy
        energy_input = tf.reduce_mean(tf.abs(x)**2)

        # Separate real and imaginary parts
        x_real, x_imag = tf.math.real(x), tf.math.imag(x)
        delay_real, delay_imag = tf.math.real(delay_info), tf.math.imag(delay_info)
        side_real, side_imag = tf.math.real(side_info), tf.math.imag(side_info)

        # Process each input in its own branch
        x_in = tf.concat([x_real, x_imag], axis=-1)
        x_in = self.process_branch(x_in, self._input_conv_x, self._res_block_x)
        
        delay_in = tf.concat([delay_real, delay_imag], axis=-1)
        delay_in = self.process_branch(delay_in, self._input_conv_delay, self._res_block_delay)
        
        side_in = tf.concat([side_real, side_imag], axis=-1)
        side_in = self.process_branch(side_in, self._input_conv_side, self._res_block_side)

        # Concatenate the processed outputs
        z = tf.concat([x_in, delay_in, side_in], axis=-1)

        # Process through the main network
        z = self.process_main_network(z)

        # Split back into real and imaginary parts
        z_real = z[..., 0:self._num_filters]
        z_imag = z[..., self._num_filters:]
        z_complex = tf.complex(z_real, z_imag)

        # Skip connection from the original 'x' to the final output
        skip_x = tf.complex(x_real, x_imag)
        z_complex = z_complex + skip_x

        # Transpose back to original shape
        z_complex = tf.transpose(z_complex, [0, 3, 1, 2])
        z_complex = tf.expand_dims(z_complex, axis=1)
        
        # Apply energy preservation
        z_complex = self.apply_energy_preservation(z_complex, energy_input)
        
        return z_complex

class ResidualBlockBatchNorm(tf.keras.layers.Layer):
    """
    A ResNet block using batch normalization and separable convolutions.
    
    This implementation follows the architecture in Figure 5(b) with:
    - Batch normalization (instead of layer normalization)
    - ReLU activation
    - Separable convolution (with dilation support)
    - Skip connection
    
    Parameters
    ----------
    filters : int
        Number of output filters
    kernel_size : tuple of int
        Kernel size as (height, width)
    dilation_rate : tuple of int
        Dilation rate as (height, width)
    """
    def __init__(self, filters, kernel_size=(3, 3), dilation_rate=(1, 1), **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        
    def build(self, input_shape):
        # First batch norm + ReLU + separable conv sequence
        self.batch_norm1 = tf.keras.layers.BatchNormalization()
        self.sep_conv1 = tf.keras.layers.SeparableConv2D(
            filters=self.filters,
            kernel_size=self.kernel_size,
            dilation_rate=self.dilation_rate,
            padding='same',
            activation=None
        )
        
        # Second batch norm + ReLU + separable conv sequence
        self.batch_norm2 = tf.keras.layers.BatchNormalization()
        self.sep_conv2 = tf.keras.layers.SeparableConv2D(
            filters=self.filters,
            kernel_size=self.kernel_size,
            dilation_rate=self.dilation_rate,
            padding='same',
            activation=None
        )
        
        # If input channels don't match output channels, add a projection
        if input_shape[-1] != self.filters:
            self.projection = tf.keras.layers.Conv2D(
                filters=self.filters,
                kernel_size=(1, 1),
                padding='same',
                activation=None
            )
        else:
            self.projection = None
            
    def call(self, inputs):
        # First separable conv block
        x = self.batch_norm1(inputs)
        x = tf.keras.activations.relu(x)
        x = self.sep_conv1(x)
        
        # Second separable conv block
        x = self.batch_norm2(x)
        x = tf.keras.activations.relu(x)
        x = self.sep_conv2(x)
        
        # Skip connection with optional projection
        if self.projection is not None:
            skip = self.projection(inputs)
        else:
            skip = inputs
            
        return x + skip


class SIPPrecoder(tf.keras.layers.Layer):
    """SIP (Signal and Information Pilots) Precoder
    
    This precoder combines the signal and pilot information using a trainable weight matrix.
    The output is: sqrt(1-A) * X + sqrt(A) * P, where A is sigmoid(Ã) and
    Ã is a trainable matrix.
    
    Parameters
    ----------
    num_subcarriers : int
        Number of effective subcarriers
    """
    
    def __init__(self, num_ofdm_symbols, num_subcarriers, **kwargs):
        super().__init__(**kwargs)
        self.num_subcarriers = num_subcarriers
        self.num_ofdm_symbols = num_ofdm_symbols
        
    def build(self, input_shape):
        # Initialize unconstrained matrix Ã with random small values
        # self.a_tilde = self.add_weight(
        #     shape=[1, self.num_subcarriers],
        #     initializer=tf.keras.initializers.RandomNormal(mean=-2.0, stddev=0.1),
        #     trainable=True,
        #     name="a_tilde"
        # )
        def logistic_initializer(shape, dtype=None, mean=-2.0, scale=1.0):
            u = tf.random.uniform(shape, minval=1e-8, maxval=1-1e-8, dtype=tf.float32)
            # Apply inverse CDF and then shift/scale
            return mean + scale * tf.math.log(u / (1 - u))

        self.a_tilde = self.add_weight(
            shape=[self.num_ofdm_symbols, self.num_subcarriers],
            initializer=lambda shape, dtype: logistic_initializer(shape, dtype, mean=-2.0, scale=0.1),
            trainable=True,
            name="a_tilde"
        )

        # self.a_tilde = self.add_weight(
        #     shape=[1, self.num_subcarriers],
        #     initializer=lambda shape, dtype: logistic_initializer(shape, dtype, mean=-2.0, scale=0.1),
        #     trainable=True,
        #     name="a_tilde"
        # ) 
    def call(self, inputs):
        x, p = inputs
        # Apply sigmoid to get A in range [0,1]
        a = tf.sigmoid(self.a_tilde)
        
        # Cast scaling factors to complex type
        sqrt_1_minus_a = tf.cast(tf.sqrt(1.0 - a), x.dtype)
        sqrt_a = tf.cast(tf.sqrt(a), x.dtype)
        
        # Calculate the precoded output
        output = sqrt_1_minus_a * x + sqrt_a * p
        
        return output
    
    def get_allocation_matrix(self):
        """Returns the allocation matrix A that controls the pilot vs signal energy.
        
        Returns
        -------
        a : tf.Tensor
            The allocation matrix A = sigmoid(Ã)
        """
        return tf.sigmoid(self.a_tilde)
    
class SIPNeuralReceiver(tf.keras.layers.Layer):
    """
    Neural receiver implementation for Signal and Information Pilots (SIP).
    
    This receiver follows Table I architecture with:
    - Input Conv2D: 64 filters, (3,3) kernel, (1,1) dilation
    - 5 ResNet blocks with specified configurations
    - Output Conv2D: m filters (num_bits_per_symbol)
    
    Supports optional pilot pattern input and CSI input.
    
    Parameters
    ----------
    num_bits_per_symbol : int
        Number of bits per symbol (m in the paper)
    with_pilot_pattern : bool
        Whether to expect pilot pattern as an input
    """
    def __init__(self, num_bits_per_symbol, with_pilot_pattern=False, **kwargs):
        super().__init__(**kwargs)
        self.num_bits_per_symbol = num_bits_per_symbol
        self.with_pilot_pattern = with_pilot_pattern
        
        # Configuration based on Table I
        self.block_configs = [
            {'filters': 128, 'kernel_size': (7, 7), 'dilation_rate': (7, 2)},
            {'filters': 128, 'kernel_size': (7, 5), 'dilation_rate': (7, 1)},
            {'filters': 128, 'kernel_size': (5, 3), 'dilation_rate': (1, 2)},
            {'filters': 128, 'kernel_size': (3, 3), 'dilation_rate': (1, 1)},
            {'filters': 128, 'kernel_size': (3, 3), 'dilation_rate': (1, 1)}
        ]
            
    def build(self, input_shape):
        # Initial Conv2D layer (64 channels as in Table I)
        self.input_conv = tf.keras.layers.Conv2D(
            filters=64,
            kernel_size=(3, 3),
            padding='same',
            activation=None
        )
        
        # Create the ResNet blocks based on configurations
        self.res_blocks = []
        for config in self.block_configs:
            self.res_blocks.append(
                ResidualBlockBatchNorm(
                    filters=config['filters'],
                    kernel_size=config['kernel_size'],
                    dilation_rate=config['dilation_rate']
                )
            )
            
        # Output Conv2D layer (m channels, where m is num_bits_per_symbol)
        self.output_conv = tf.keras.layers.Conv2D(
            filters=self.num_bits_per_symbol,
            kernel_size=(1, 1),
            padding='same',
            activation=None
        )
    
    def call(self, inputs):
        """
        Process inputs through the neural network.
        
        Parameters
        ----------
        inputs : list
            - If with_pilot_pattern=False and no CSI:
              [y, no] where:
              y : [batch_size, num_rx_antenna, num_ofdm_symbols, num_subcarriers], tf.complex
                  Received post-DFT samples.
              no : [batch_size], tf.float32
                  Noise variance.
                  
            - If with_pilot_pattern=True and no CSI:
              [y, pilot_pattern, no] where:
              pilot_pattern : [batch_size, num_ofdm_symbols, num_subcarriers], tf.float32
                              BPSK pilot pattern used in transmission.
                              
            - If with_pilot_pattern=False with CSI:
              [y, h, no] where:
              h : [batch_size, num_rx_antenna, num_tx_antenna, num_ofdm_symbols, num_subcarriers], tf.complex
                  Channel frequency response.
                  
            - If with_pilot_pattern=True with CSI:
              [y, h, pilot_pattern, no]
                  
        Returns
        -------
        : [batch_size, num_ofdm_symbols, num_subcarriers, num_bits_per_symbol]
            LLRs on the transmitted bits.
        """
        # Parse inputs based on configuration
        if self.with_pilot_pattern:
            if len(inputs) == 3:  # [y, pilot_pattern, no]
                y, pilot_pattern, no = inputs
                h = None
            else:  # [y, h, pilot_pattern, no]
                y, h, pilot_pattern, no = inputs
        else:
            if len(inputs) == 2:  # [y, no]
                y, no = inputs
                h = None
                pilot_pattern = None
            else:  # [y, h, no]
                y, h, no = inputs
                pilot_pattern = None
            
        # Convert noise to log10 scale
        no = log10(no)
        
        # C2R: Convert complex to real (stack real and imaginary parts)
        # Putting antenna dimension last for proper channel arrangement
        y = tf.transpose(y, [0, 2, 3, 1])  # [batch, ofdm_symbols, subcarriers, num_antennas]
        
        # Stack real and imaginary parts of y along the channel dimension
        y_real = tf.math.real(y)
        y_imag = tf.math.imag(y)
        
        # Create input tensor with noise information
        no = tf.expand_dims(tf.expand_dims(tf.expand_dims(no, 1), 1), 1)  # [batch, 1, 1, 1]
        no = tf.tile(no, [1, tf.shape(y)[1], tf.shape(y)[2], 1])  # [batch, ofdm_symbols, subcarriers, 1]
        
        # Prepare inputs for concatenation
        inputs_to_concat = [y_real, y_imag]
        
        # Add CSI if provided
        if h is not None:
            # Reshape channel matrix for proper stacking
            h = tf.transpose(h, [0, 3, 4, 1, 2])  # [batch, ofdm_symbols, subcarriers, rx_ant, tx_ant]
            h_shape = tf.shape(h)
            h = tf.reshape(h, [h_shape[0], h_shape[1], h_shape[2], h_shape[3] * h_shape[4]])  # Flatten rx-tx dimensions
            
            # Stack real and imaginary parts of h
            h_real = tf.math.real(h)
            h_imag = tf.math.imag(h)
            
            inputs_to_concat.extend([h_real, h_imag])
            
        # Add pilot pattern if provided
        if pilot_pattern is not None:
            # Ensure pilot pattern has the right shape
            if len(pilot_pattern.shape) < 4:
                # Add channel dimension if needed
                pilot_pattern = tf.expand_dims(pilot_pattern, -1)
            pilot_pattern = tf.transpose(pilot_pattern, [0, 2, 3, 1])
            inputs_to_concat.append(pilot_pattern)
            
        # Add noise information
        inputs_to_concat.append(no)
            
        # Concatenate all inputs
        z = tf.concat(inputs_to_concat, axis=-1)
            
        # Process through the network
        z = self.input_conv(z)
        
        # ResNet blocks
        for block in self.res_blocks:
            z = block(z)
            
        # Output conv
        z = self.output_conv(z)
        
        return z