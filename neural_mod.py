import numpy as np
import tensorflow as tf
import math 
import os

from sionna.mimo import StreamManagement
from sionna.ofdm import ResourceGrid, ResourceGridMapper, LSChannelEstimator, LMMSEEqualizer, LMMSEInterpolator
from sionna.ofdm import OFDMModulator, OFDMDemodulator, ZFPrecoder, RemoveNulledSubcarriers, ResourceGridDemapper
from sionna.channel.tr38901 import AntennaArray, CDL, TDL, Antenna
from sionna.channel import subcarrier_frequencies, cir_to_ofdm_channel, cir_to_time_channel, time_lag_discrete_time_channel, time_to_ofdm_channel
from sionna.channel import ApplyOFDMChannel, ApplyTimeChannel, OFDMChannel, TimeChannel, AWGN
from sionna.fec.ldpc.encoding import LDPC5GEncoder
from sionna.fec.ldpc.decoding import LDPC5GDecoder
from sionna.fec.polar.encoding import Polar5GEncoder
from sionna.fec.polar.decoding import Polar5GDecoder
from sionna.fec.turbo import TurboEncoder, TurboDecoder
from sionna.mapping import Mapper, Demapper, Constellation
from sionna.utils import BinarySource, ebnodb2no, insert_dims, flatten_last_dims, log10, expand_to_rank
from models import SIPPrecoder, SIPNeuralReceiver
from models_end import NeuralPrecoder, NeuralReceiver, ToyPrecoder
from utils import extract_grid_elements, update_grid_elements
from dataclasses import dataclass, field
from dataclasses_json import dataclass_json

@dataclass_json
@dataclass
class OFDMConfig:
    # Core parameters
    domain: str = "time"                  # "time" or "freq"
    system: str = "neural-receiver"       # "neural-receiver", "baseline-perfect-csi", "baseline-ls-estimation"
    experiment: str = "default"
    training: bool = False
    
    # Channel parameters
    channel_model: str = "tdl"            # "cdl" or "tdl" or "awgn"
    channel_type: str = "C"               # "A", "B", "C", "D", "E" or "awgn"
    delay_spread: float = 100e-9          # seconds
    min_speed: float = 20.0                   # m/s, used for both min and max
    max_speed: float = 20.0                   # m/s, used for both min and max
    
    # OFDM parameters
    carrier_frequency: float = 2.6e9      # Hz
    subcarrier_spacing: float = 15e3      # Hz
    num_subcarriers: int = 128
    num_ofdm_symbols: int = 14
    cyclic_prefix_length: int = 6
    
    # Resource grid configuration
    dc_null: bool = True
    num_guard_carriers: list = field(default_factory=lambda: [5, 6])
    pilot_pattern: str = "kronecker"
    pilot_loc: list = field(default_factory=lambda: [2, 11])
    include_pilot: bool = True
    # permute_grid: bool = False
    
    # Modulation and coding
    modulation: str = "qam"               # "qam", "neural", "custom"
    num_bits_per_symbol: int = 6
    code: str = "ldpc"
    coderate: float = 0.5
    quantized_bps : int = None
    max_n : int = None

    # Antenna 
    num_bs_ant : int = 1
    num_ut_ant : int = 1
    
    # Neural network configuration
    precoder_mode: str = "nrx"
    num_conv_channels: int = 64
    tx_num_conv_channels: int = None
    num_layers: int = 4
    tx_num_layers: int = None
    num_filters: int = 1                  # Default to num_bs_ant
    norm_type: str = "full"               # "full" or "channel"
    rx_csi: bool = False
    kernel_size : int = None


    sip_include_pilot: bool = True
    gaussian_sigma : float = 1.0

    models: str = 'end'

    def __post_init__(self):
        # Set derived parameters or defaults
        if self.num_filters is None:
            self.num_filters = self.num_bs_ant
            
        if self.tx_num_conv_channels is None:
            self.tx_num_conv_channels = self.num_conv_channels if self.precoder_mode != "nrx" else 0
            
        if self.tx_num_layers is None:
            self.tx_num_layers = self.num_layers if self.precoder_mode != "nrx" else 0
            
        # Normalize channel type
        if self.channel_model == "tdl" and "_" in self.channel_type:
            self.channel_type = self.channel_type.split("_")[1].upper()

        if "sip" in self.precoder_mode:
            self.pilot_loc = []

        if len(self.pilot_loc) == 0:
            self.pilot_pattern = "empty"
            self.include_pilot = False




class OFDMSimulation(tf.keras.Model):
    """This Keras model simulates OFDM MIMO transmissions over the CDL model.

    Simulates point-to-point transmissions between a UT and a BS.
    Uplink and downlink transmissions can be realized with either perfect CSI
    or channel estimation. ZF Precoding for downlink transmissions is assumed.
    The receiver (in both uplink and downlink) applies LS channel estimation
    and LMMSE MIMO equalization. A 5G LDPC code as well as QAM modulation are
    used.

    Parameters
    ----------
    domain : One of ["time", "freq"], str
        Determines if the channel is modeled in the time or frequency domain.
        Time-domain simulations are generally slower and consume more memory.
        They allow modeling of inter-symbol interference and channel changes
        during the duration of an OFDM symbol.

    direction : One of ["uplink", "downlink"], str
        For "uplink", the UT transmits. For "downlink" the BS transmits.

    cdl_model : One of ["A", "B", "C", "D", "E"], str
        The CDL model to use. Note that "D" and "E" are LOS models that are
        not well suited for the transmissions of multiple streams.

    delay_spread : float
        The nominal delay spread [s].

    perfect_csi : bool
        Indicates if perfect CSI at the receiver should be assumed. For downlink
        transmissions, the transmitter is always assumed to have perfect CSI.

    speed : float
        The UT speed [m/s].

    cyclic_prefix_length : int
        The length of the cyclic prefix in number of samples.

    pilot_loc : list, int
        List of integers defining the OFDM symbol indices that are reserved
        for pilots.

    subcarrier_spacing : float
        The subcarrier spacing [Hz]. Defaults to 15e3.

    Input
    -----
    batch_size : int
        The batch size, i.e., the number of independent Mote Carlo simulations
        to be performed at once. The larger this number, the larger the memory
        requiremens.

    ebno_db : float
        The Eb/No [dB]. This value is converted to an equivalent noise power
        by taking the modulation order, coderate, pilot and OFDM-related
        overheads into account.

    Output
    ------
    b : [batch_size, 1, num_streams, k], tf.float32
        The tensor of transmitted information bits for each stream.

    b_hat : [batch_size, 1, num_streams, k], tf.float32
        The tensor of received information bits for each stream.
    """

    def __init__(self, config):
        super().__init__()

        self.config = config
    
        self._init_resource_grid()
        self._init_channel_model()
        self._init_modulation()
        # if not config.training:
        #     self._init_coding()
        self._init_baseline_components()
        self._init_neural_components()

    def _init_resource_grid(self):
        """Initialize the resource grid based on configuration."""
        config = self.config
        
        # Stream management
        self._sm = StreamManagement(np.array([[1]]), 1)
        
        # Create the resource grid
        self._rg = ResourceGrid(
            num_ofdm_symbols=config.num_ofdm_symbols,
            fft_size=config.num_subcarriers,
            subcarrier_spacing=config.subcarrier_spacing,
            num_tx=1,
            num_streams_per_tx=1,
            cyclic_prefix_length=config.cyclic_prefix_length,
            num_guard_carriers=config.num_guard_carriers,
            dc_null=config.dc_null,
            pilot_pattern=config.pilot_pattern,
            pilot_ofdm_symbol_indices=config.pilot_loc
        )
        
        # Calculate coding parameters
        self._n = int(self._rg.num_data_symbols * config.num_bits_per_symbol)
        self._k = int(self._n * config.coderate)

    def _init_channel_model(self):
        """Initialize the channel model based on configuration."""
        config = self.config
        
        # Set up frequencies
        self._frequencies = subcarrier_frequencies(self._rg.fft_size, self._rg.subcarrier_spacing)
        
        # Check for AWGN channel
        if config.channel_type.lower() == "awgn":
            self.awgn_channel = True
            if config.domain == "time":
                self._channel_time = AWGN()
        else:
            self.awgn_channel = False
            # Create CDL or TDL channel
            if config.channel_model.lower() == 'cdl':
                self._ut_array = AntennaArray(num_rows=1,
                                num_cols=self.config.num_ut_ant,  # Single antenna
                                polarization="single",  # You can set this to "single" if polarization isn't required
                                polarization_type="V",  # Adjust if needed
                                antenna_pattern="38.901",  # Antenna pattern
                                carrier_frequency=self.config.carrier_frequency)
                self._bs_array = AntennaArray(num_rows=1,
                                num_cols=self.config.num_bs_ant,  # Single antenna
                                polarization="single",  # You can set this to "single" if polarization isn't required
                                polarization_type="V",  # Adjust if needed
                                antenna_pattern="38.901",  # Antenna pattern
                                carrier_frequency=self.config.carrier_frequency)
                self._channel_model = CDL(
                    model=config.channel_type,
                    delay_spread=config.delay_spread,
                    carrier_frequency=config.carrier_frequency,
                    ut_array=self._ut_array,
                    bs_array=self._bs_array,
                    direction="uplink",
                    min_speed=config.min_speed,
                    max_speed=config.max_speed
                )
            else:  # TDL model
                self._channel_model = TDL(
                    model=config.channel_type,
                    delay_spread=config.delay_spread,
                    carrier_frequency=config.carrier_frequency,
                    min_speed=config.min_speed,
                    max_speed=config.max_speed
                )
        
        # Setup domain-specific channel components
        if config.domain == "freq":
            self._channel_freq = OFDMChannel(
                self._channel_model, self._rg, normalize_channel=True, return_channel=True
            )
        elif config.domain == "time":
            self._l_min, self._l_max = time_lag_discrete_time_channel(self._rg.bandwidth)
            self._l_tot = self._l_max - self._l_min + 1
            
            if not self.awgn_channel:
                self._channel_time = ApplyTimeChannel(
                    self._rg.num_time_samples,
                    l_tot=self._l_tot,
                    add_awgn=True
                )
            
            self._modulator = OFDMModulator(config.cyclic_prefix_length)
            self._demodulator = OFDMDemodulator(
                config.num_subcarriers, 
                self._l_min, 
                config.cyclic_prefix_length
            )

    def _init_neural_components(self):
        """Initialize neural network components."""
        config = self.config

        # Init precoder based on mode
        precoder_mode = config.precoder_mode.replace("new_", "")
        if precoder_mode == "nm" or precoder_mode == "sip_nm":
            if config.models == 'end':
                if config.experiment == 'shallow':
                    self._neural_precoder = NeuralPrecoderAblation(
                        config.tx_num_conv_channels, 
                        config.num_filters,
                        num_res_blocks=1,                    # shallow network: 1 residual block
                        res_kernel_size=(7, 5),              # keep original kernel size
                        res_dilation=(7, 2),                 # keep original dilation
                        initial_res_kernel=(7, 5),
                        initial_res_dilation=(7, 2)
                    )
                
                elif config.experiment == 'kernel_size':
                    self._neural_precoder = NeuralPrecoderAblation(
                        config.tx_num_conv_channels,
                        config.num_filters,
                        num_res_blocks=4,                    # keep original depth
                        res_kernel_size=config.kernel_size,  # use config.kernel_size
                        res_dilation=(1, 1),                 # no dilation for fair comparison
                        initial_res_kernel=config.kernel_size,
                        initial_res_dilation=(1, 1)
                    )
                
                elif config.experiment == 'depth':
                    self._neural_precoder = NeuralPrecoderAblation(
                        config.tx_num_conv_channels,
                        config.num_filters,
                        num_res_blocks=config.tx_num_layers,         # use config.depth
                        res_kernel_size=(5, 5),              # standardized kernel
                        res_dilation=(1, 1),                 # no dilation
                        initial_res_kernel=(5, 5),
                        initial_res_dilation=(1, 1)
                    )


                else:
                    self._neural_precoder = NeuralPrecoder(
                        config.tx_num_conv_channels, 
                        config.num_filters, 
                        experiment = config.experiment,
                        # permute_grid=config.permute_grid
                    )
        # Removed np_csi functionality
        elif "toy" in precoder_mode:
            self._neural_precoder = ToyPrecoder(
                2, config.precoder_mode, sigma = config.gaussian_sigma
            )

        if "sip" in precoder_mode:
            # Initialize pilot matrix P with BPSK symbols (random +1/-1 with zero mean)
            self._pilot_matrix = tf.complex(
                tf.cast(tf.random.stateless_uniform(
                    [self.config.num_ofdm_symbols, self._rg.num_effective_subcarriers], 
                    seed=[42, 0],
                    minval=0, 
                    maxval=2, 
                    dtype=tf.int32
                ) * 2 - 1, tf.float32),  # Convert 0/1 to -1/+1 as real part
                tf.zeros([self.config.num_ofdm_symbols, self._rg.num_effective_subcarriers], dtype=tf.float32)  # Zero imaginary part
            )
            self._pilot_matrix = tf.expand_dims(tf.expand_dims(self._pilot_matrix, 0), 0)

            # Create SIP precoder
            self._sip_precoder = SIPPrecoder(num_ofdm_symbols=self.config.num_ofdm_symbols,
                                             num_subcarriers=self._rg.num_effective_subcarriers)
        
        # Get the constellation points from Sionna
        if self.config.quantized_bps is not None:
            # get qam constellation with self.config.quantize_bps number of bits
            q_constellation = Constellation(
                "qam",
                self.config.quantized_bps,
                trainable=False,
                center=True,
                normalize=True
            )
            self._q_constellation_points = tf.cast(q_constellation.points, tf.complex64)

        # Init receiver
        if "sip" not in precoder_mode:
            # Standard neural receiver for end-to-end models
            self._neural_receiver = NeuralReceiver(
                config.num_conv_channels, 
                config.num_bits_per_symbol, 
                with_pilot_pattern=config.include_pilot
            )
        else:
            # SIP neural receiver
            with_pilot_pattern = config.sip_include_pilot if hasattr(config, 'sip_include_pilot') else False
            self._neural_receiver = SIPNeuralReceiver(
                num_bits_per_symbol=config.num_bits_per_symbol,
                with_pilot_pattern=with_pilot_pattern
            )

        
    def _init_modulation(self):
        """Initialize modulation components based on configuration."""
        config = self.config
        self._binary_source = BinarySource()
        if config.modulation == "neural" or config.modulation == "custom":# or config.precoder_mode == "sip":
            trainable = True
            modulation_type = "custom" if config.modulation == "custom" else "qam"
            
            constellation = Constellation(
                modulation_type, 
                config.num_bits_per_symbol, 
                trainable=trainable, 
                center=True, 
                normalize=True
            )
            self.constellation = constellation
            self._mapper = Mapper(
                "custom", 
                config.num_bits_per_symbol, 
                constellation=constellation
            )
            self._demapper = Demapper("app", "custom", config.num_bits_per_symbol, constellation=constellation)
        else:
            if config.modulation == "qam":
                self._mapper = Mapper("qam", config.num_bits_per_symbol)
                self._demapper = Demapper("app", "qam", config.num_bits_per_symbol)

            elif config.modulation in ["psk", "dpsk"]:
                M = 2**config.num_bits_per_symbol
                m = np.arange(M)

                # Optional Gray mapping for PSK
                m = m ^ (m >> 1)              # binary‑to‑Gray permutation

                points = np.exp(1j * 2*np.pi * m / M)          # unit circle
                points = points / np.sqrt(np.mean(np.abs(points)**2))      
                points = tf.constant(points, dtype=tf.complex64)         
                constellation = Constellation("custom",
                                        config.num_bits_per_symbol,
                                        initial_value=points,   # TensorFlow dtype
                                        normalize=False)
                
                self._mapper = Mapper(
                    "custom",
                    config.num_bits_per_symbol,
                    constellation=constellation
                )
                self._demapper = Demapper("app", "custom", config.num_bits_per_symbol, constellation=constellation)
            
        self._rg_mapper = ResourceGridMapper(self._rg)
        # Used to extract data-carrying resource elements
        self._rg_demapper = ResourceGridDemapper(self._rg, self._sm)

    # def _init_coding(self):
    #     """Initialize coding components."""
    #     # if self.config.code == 'ldpc':
    #     #     self._encoder = LDPC5GEncoder(self._k, self._n)
    #     #     self._decoder = LDPC5GDecoder(self._encoder, hard_out=True)
    #     if self.config.code == 'ldpc':
    #         # user‐overrideable cap (default 8448)
    #         max_k = getattr(self.config, 'max_ldpc_k', 8448)

    #         k = self._k
    #         # number of blocks
    #         num_blocks = (k + max_k - 1) // max_k

    #         # if k <= max_k, then num_blocks=1 → no padding
    #         total_k = num_blocks * max_k
    #         pad_len = total_k - k

    #         # record for call()
    #         self._ldpc_num_blocks = num_blocks
    #         self._ldpc_max_k      = (k if num_blocks == 1 else max_k)
    #         self._ldpc_pad_len    = (0 if num_blocks == 1 else pad_len)
    #         # each block’s coded length
    #         self._ldpc_n_cb       = int(self._ldpc_max_k / self.config.coderate)

    #         # single encoder/decoder handles all blocks
    #         self._ldpc_encoder = LDPC5GEncoder(self._ldpc_max_k,
    #                                         self._ldpc_n_cb)
    #         self._ldpc_decoder = LDPC5GDecoder(self._ldpc_encoder,
    #                                         hard_out=True)

    #     elif self.config.code == 'polar':
    #         self._encoder = Polar5GEncoder(self._k, self._n)
    #         self._decoder = Polar5GDecoder(encoder = self._encoder, # connect the Polar decoder to the encoder
    #                                 dec_type   = "SCL", # can be also "SC" or "BP"
    #                                 list_size  = 8)
    #     elif self.config.code == 'turbo':
    #         self._encoder = TurboEncoder()


    def _init_baseline_components(self):
        """Initialize components for baseline receivers."""
        config = self.config
        
        if self.config.system == 'baseline-perfect-csi':
            self._remove_nulled_scs = RemoveNulledSubcarriers(self._rg)
        elif self.config.system == 'baseline-ls-estimation':
            self._ls_est = LSChannelEstimator(self._rg, interpolation_type="nn")
        elif self.config.system == 'baseline-lmmse-estimation':
            
            # R_freq, R_time = self.estimate_cdl_covariances(
            #     num_mc=100000,    # total draws
            #     batch_size=1000   # drawn per loop
            # )
            R_freq, R_time = self.get_or_compute_covs(
                num_mc=100_000,
                batch_size=1_000
            )
            lmmse_interp = LMMSEInterpolator(
                pilot_pattern=self._rg.pilot_pattern,
                cov_mat_time=R_time,
                cov_mat_freq=R_freq,
                order="f-t"     # freq→time
            )
            self._ls_est = LSChannelEstimator(
                resource_grid=self._rg,
                interpolation_type="nn",
                interpolator=lmmse_interp
            )
            self._ls_est_nn = LSChannelEstimator(self._rg, interpolation_type="nn")

        # Components required by both baselines
        self._lmmse_equ = LMMSEEqualizer(self._rg, self._sm)
        # self._baseline_mapper = Mapper("qam", config.num_bits_per_symbol)
        # self._baseline_demapper = Demapper("app", "qam", config.num_bits_per_symbol)

    def _apply_ste_qam_quantization(self, x_complex):
        """
        Apply QAM quantization with straight-through estimation for gradients.
        """
        # Forward pass: Find nearest constellation point (hard quantization)
        @tf.custom_gradient
        def quantize_with_straight_through(x):
            # Find closest constellation point
            x_reshaped = tf.reshape(x, [-1])
            
            # Find nearest neighbor in the constellation
            points = self._q_constellation_points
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

    def get_or_compute_covs(self,
                            num_mc: int,
                            batch_size: int):
        """Load covariance mats if on disk, else estimate & save them."""
        # 1) build the cache path
        cm  = self.config.channel_model
        ct  = self.config.channel_type
        vmin, vmax = self.config.min_speed, self.config.max_speed
        cache_dir = os.path.join("covs", f"{cm}_{ct}_{vmin}_{vmax}")
        os.makedirs(cache_dir, exist_ok=True)

        freq_path = os.path.join(cache_dir, "freq.npy")
        time_path = os.path.join(cache_dir, "time.npy")

        # 2) try loading
        if os.path.isfile(freq_path) and os.path.isfile(time_path):
            R_freq = np.load(freq_path)
            R_time = np.load(time_path)
            # convert back to tf.Tensor
            return (tf.constant(R_freq, dtype=tf.complex64),
                    tf.constant(R_time, dtype=tf.complex64))

        # 3) else compute
        R_freq, R_time = self.estimate_cdl_covariances(
            num_mc=num_mc,
            batch_size=batch_size
        )
        # move to numpy & save
        np.save(freq_path, R_freq.numpy())
        np.save(time_path, R_time.numpy())
        return R_freq, R_time
    
    def estimate_cdl_covariances(self,
                                 num_mc: int = 2**12,
                                 batch_size: int = 512) \
                                 -> tuple[tf.Tensor, tf.Tensor]:
        r"""Estimate R_freq and R_time via Monte-Carlo on your CDL-C model.

        Returns
        -------
        R_freq : [N_sc, N_sc], tf.complex64
            Frequency-domain covariance across effective subcarriers.
        R_time : [N_sym, N_sym], tf.complex64
            Time-domain covariance across OFDM symbols.
        """
        # dims
        N_sym = self._rg.num_ofdm_symbols
        N_sc  = self._rg.num_effective_subcarriers
        # accumulators
        Rf_acc = tf.zeros([N_sc, N_sc], dtype=tf.complex64)
        Rt_acc = tf.zeros([N_sym, N_sym], dtype=tf.complex64)
        tot_f = 0
        tot_t = 0
        # how many loops
        n_loops = num_mc // batch_size

        for _ in range(n_loops):
            # 1) draw a batch of channels in time
            a, tau = self._channel_model(
                batch_size,
                self._rg.num_time_samples + self._l_tot - 1,
                self._rg.bandwidth
            )
            h_time = cir_to_time_channel(
                self._rg.bandwidth, a, tau,
                l_min=self._l_min, l_max=self._l_max,
                normalize=True
            )
            # 2) convert to OFDM freq‐response
            h_freq = time_to_ofdm_channel(h_time, self._rg, self._l_min)
            # now h_freq has shape
            # [batch, num_rx, num_rx_ant, num_tx, num_streams, N_sym, N_sc]

            # — for most single-stream single-antenna sims you can collapse to:
            hf = tf.reshape(h_freq, [batch_size, N_sym, N_sc])  # [B, N_sym, N_sc]

            # --- frequency covariance: treat each (batch, sym) as one sample
            Hf_flat = tf.reshape(hf, [batch_size * N_sym, N_sc])  # [B⋅N_sym, N_sc]
            Rf_acc += tf.matmul(Hf_flat,
                                tf.math.conj(Hf_flat),
                                adjoint_a=True)                       # [N_sc,N_sc]
            tot_f  += Hf_flat.shape[0]

            # --- time covariance: treat each (batch, sc) as one sample
            Ht_flat = tf.reshape(tf.transpose(hf, [0,2,1]),  # [B, N_sc, N_sym]
                                 [batch_size * N_sc, N_sym])  # [B⋅N_sc, N_sym]
            Rt_acc += tf.matmul(Ht_flat,
                                tf.math.conj(Ht_flat),
                                adjoint_a=True)                       # [N_sym,N_sym]
            tot_t  += Ht_flat.shape[0]

        # finalize
        R_freq = Rf_acc / tf.cast(tot_f, tf.complex64)
        R_time = Rt_acc / tf.cast(tot_t, tf.complex64)

        return R_freq, R_time
    
    @tf.function  # Run in graph mode. See https://www.tensorflow.org/guide/function
    def call(self, c, ebno_db):
        # input is codewords, noise level
        batch_size = c.shape[0]
        no = ebnodb2no(ebno_db, self.config.num_bits_per_symbol, self.config.coderate, self._rg)

        # Outer coding is only performed if not training
        # if self.config.training:
        #     c = self._binary_source([batch_size, 1, 1, self._n])
        # else:
        #     b = self._binary_source([batch_size, 1, 1, self._k])
        #     c = self._encoder(b)
        precoder_output = None 

        x = self._mapper(c)
        x_rg = self._rg_mapper(x)
        
        ######################################## Time domain channel generation ########################################

        # if not self.config.include_pilot: 
        non_pilot_symbols = np.setdiff1d(np.arange(self.config.num_ofdm_symbols), self.config.pilot_loc)
        # else: #include the pilots in input to precoder
        #     non_pilot_symbols = np.arange(self.config.num_ofdm_symbols)

        if self.config.system == "neural-receiver":
            if self.config.precoder_mode == "np" or "toy" in self.config.precoder_mode:
                # Extract values to process
                x_rg_eff = extract_grid_elements(x_rg, non_pilot_symbols, self._rg.effective_subcarrier_ind)
                # Process with neural network
                precoder_output = self._neural_precoder(tf.squeeze(x_rg_eff, axis=1))
                if self.config.quantized_bps is not None:
                    precoder_output = self._apply_ste_qam_quantization(precoder_output)
                # Update original tensor with processed values
                x_rg = update_grid_elements(x_rg, precoder_output, non_pilot_symbols, self._rg.effective_subcarrier_ind)


            elif self.config.precoder_mode == "np_csi":
                # Extract values to process
                x_rg_eff = extract_grid_elements(x_rg, non_pilot_symbols, self._rg.effective_subcarrier_ind)
                h_freq_eff = extract_grid_elements(h_freq, non_pilot_symbols, self._rg.effective_subcarrier_ind)
                # Process with neural network
                precoder_output = self._neural_precoder([tf.squeeze(x_rg_eff, axis=1), tf.squeeze(h_freq_eff, axis=[1, 2, 3])])
                # Update original tensor with processed values
                x_rg = update_grid_elements(x_rg, precoder_output, non_pilot_symbols, self._rg.effective_subcarrier_ind)

            elif self.config.precoder_mode == "sip":
                # Extract values to process
                x_rg_eff = extract_grid_elements(x_rg, non_pilot_symbols, self._rg.effective_subcarrier_ind)
                x_eff = tf.squeeze(x_rg_eff, axis=1)
                
                # Expand pilot matrix to match batch size
                batch_size = tf.shape(x_eff)[0]
                p = tf.tile(self._pilot_matrix, [batch_size, 1, 1, 1])  # Shape: [batch_size, 14, 60]


                
                # Process with neural network
                precoder_output = self._sip_precoder([x_eff, p])
                
                # Update original tensor with processed values
                x_rg = update_grid_elements(x_rg, precoder_output, non_pilot_symbols, self._rg.effective_subcarrier_ind)
            
            elif self.config.precoder_mode == "sip_nm":
                # Extract values to process
                x_rg_eff = extract_grid_elements(x_rg, non_pilot_symbols, self._rg.effective_subcarrier_ind)
                precoder_output_np = self._neural_precoder(tf.squeeze(x_rg_eff, axis=1))
                x_eff = tf.squeeze(precoder_output_np, axis=1)
                
                # Expand pilot matrix to match batch size
                batch_size = tf.shape(x_eff)[0]
                p = tf.tile(self._pilot_matrix, [batch_size, 1, 1, 1])  # Shape: [batch_size, 14, 60]


                
                # Process with neural network
                precoder_output = self._sip_precoder([x_eff, p])
                
                # Update original tensor with processed values
                x_rg = update_grid_elements(x_rg, precoder_output, non_pilot_symbols, self._rg.effective_subcarrier_ind)   

        x_time = self._modulator(x_rg)
        
        # if self.config.domain == "time":
        a, tau = self._channel_model(batch_size, self._rg.num_time_samples + self._l_tot - 1, self._rg.bandwidth)                
        h_time = cir_to_time_channel(self._rg.bandwidth, a, tau, l_min=self._l_min, l_max=self._l_max, normalize=True)                 
        h_freq = time_to_ofdm_channel(h_time, self._rg, self._l_min)

        ######################################## channel generation complete ########################################
        if not self.awgn_channel:
            y_time = self._channel_time([x_time, h_time, no])
        else:
            y_time = self._channel_time((x_time, no))
        y = self._demodulator(y_time)
        # H = extract_H(self._rg, a_2, tau, self._modulator, self._channel_time, self._demodulator, no)
        ## Receiver
        # Three options for the receiver depending on the value of ``system``
        no = tf.fill([batch_size], no)

        # elif self.config.domain == "freq":

        #     no = tf.fill([batch_size], no)
        #     # y,h_freq = self._channel_freq(x_rg, no)
        #     y, h_freq = self._channel_freq([x_rg, no])

        if "baseline" in self.config.system:
            if self.config.channel_model == "awgn":
                x_hat = tf.gather(y, self._rg.effective_subcarrier_ind, axis=-1)
                non_pilot_symbols1 = np.setdiff1d(np.arange(self.config.num_ofdm_symbols), self.config.pilot_loc)
                x_hat = tf.gather(x_hat, non_pilot_symbols1, axis=-2)
                shape = tf.shape(x_hat)
                x_hat = tf.reshape(x_hat, tf.concat([shape[:-2], [shape[-2] * shape[-1]]], axis=0))
                no_eff = no
            else:
                if self.config.system == 'baseline-perfect-csi':
                    h_hat = self._remove_nulled_scs(h_freq)
                    err_var = 0.0
                elif self.config.system == 'baseline-ls-estimation' or self.config.system == 'baseline-lmmse-estimation':
                    h_hat, err_var = self._ls_est([y, no])  # LS channel estimation with nearest-neighbor
                x_hat, no_eff = self._lmmse_equ([y, h_hat, err_var, no])  # LMMSE equalization
            no_eff_ = expand_to_rank(no_eff, tf.rank(x_hat))
            llr = self._demapper([x_hat, no_eff_])  # Demapping

        elif self.config.system == "neural-receiver":
            if "sip" not in self.config.precoder_mode:
                # The neural receiver computes LLRs from the frequency domain received symbols and N0
                y = tf.squeeze(y, axis=1)
                if not self.config.rx_csi : 
                    rx_input = [y, no]
                else:
                    rx_input = [y, tf.squeeze(h_freq, axis=[1, 2, 3]), no]
                if self.config.include_pilot : 
                    # 1) pull out the non-pilot symbols exactly as you do for precoding
                    pilot_mask = tf.identity(x_rg)
                    data_mask = extract_grid_elements(
                        pilot_mask,
                        non_pilot_symbols,
                        self._rg.effective_subcarrier_ind
                    )                   # shape [batch, 1, P, F]

                    # 2) make a zeros tensor matching the squeezed shape [batch, P, F]
                    zeros = tf.zeros_like(tf.squeeze(data_mask, axis=1))

                    # 3) write those zeros back into x_rg at the non-pilot positions
                    pilot_mask = update_grid_elements(
                        pilot_mask,
                        zeros,                   # will be broadcast into the 1-dim slot
                        non_pilot_symbols,
                        self._rg.effective_subcarrier_ind
)
                    rx_input = rx_input + [tf.squeeze(pilot_mask, axis=1)]

                llr = self._neural_receiver(rx_input)
                llr = insert_dims(llr, 2, 1)  # Reshape the input to fit what the resource grid demapper is expected
                llr = self._rg_demapper(llr)  # Extract data-carrying resource elements. The other LLRs are discarded
                llr = tf.reshape(llr, [batch_size, 1, 1, self._n])  # Reshape the LLRs to fit what the outer decoder is expected
            else: #sip
                y = tf.squeeze(y, axis=1)
        
                # Prepare receiver inputs
                rx_inputs = [y]
                if self.config.rx_csi:
                    rx_inputs.append(tf.squeeze(h_freq, axis=[1, 2, 3]))
                
                # Add pilot pattern if the receiver expects it
                if hasattr(self._neural_receiver, 'with_pilot_pattern') and self._neural_receiver.with_pilot_pattern:
                    p = tf.tile(self._pilot_matrix, [batch_size, 1, 1, 1])
                    rx_inputs.append(tf.math.real(p))
                
                # Add noise level
                rx_inputs.append(no)
                
                # Call neural receiver
                llr = self._neural_receiver(rx_inputs)
                llr = insert_dims(llr, 2, 1)  # Reshape the input to fit what the resource grid demapper is expected
                llr = self._rg_demapper(llr)  # Extract data-carrying resource elements. The other LLRs are discarded
                llr = tf.reshape(llr, [batch_size, 1, 1, self._n])  # Reshape the LLRs to fit what the outer decoder is expected
        outputs =   {
            'llr': llr,
            'x_time': x_time,
            'precoder_output': precoder_output
            }
        return outputs

    def get_sip_allocation_matrix(self):
        """Returns the allocation matrix A that controls the pilot vs signal energy.
        
        Returns
        -------
        a : tf.Tensor
            The allocation matrix A = sigmoid(Ã)
        """
        if not hasattr(self, '_sip_precoder'):
            raise AttributeError("SIP precoder not initialized. Make sure precoder_mode='sip'")
        
        return tf.sigmoid(self._sip_precoder.a_tilde)


class SimulationWrapper(tf.keras.Model):
    def __init__(self, ofdmsim):
        super(SimulationWrapper, self).__init__()
        self.ofdmsim = ofdmsim
        self._binary_source = BinarySource()
        total_data_bits = self.ofdmsim._n
        # self._k = self.ofdmsim._k


        # self._encoder = LDPC5GEncoder(self._k, self._n)
        # self._decoder = LDPC5GDecoder(self._encoder, hard_out=True)

        if self.config.code == 'ldpc':
            # LDPC segmentation parameters
            if getattr(self.config, 'max_n', None) is not None:
                max_n = self.config.max_n
            else:
                max_n = int(8448 / self.config.coderate)

            if total_data_bits <= max_n:
                self._code_n = self._n 
                self._code_k = self._k
                self._ldpc_num_blocks = 1 
                self._ldpc_pad_len = 0
            else:
                self._ldpc_num_blocks = total_data_bits // max_n  # ceil division
                total_n = self._ldpc_num_blocks * max_n
                self._ldpc_pad_len = total_data_bits - total_n
                self._code_k = int(max_n * self.config.coderate)
                self._code_n = max_n
                print(f"Num data position = {self._n}, Blocks = {self._ldpc_num_blocks}, Pad = {self._ldpc_pad_len}, CL = {self._code_n}")

            # single encoder/decoder for all blocks
            self._encoder = LDPC5GEncoder(self._code_k,
                                        self._code_n)
            self._decoder = LDPC5GDecoder(self._encoder,
                                        hard_out=True)

        elif self.config.code == 'polar':
            if getattr(self.config, 'max_n', None) is not None:
                max_n = self.config.max_n
            else:
                max_n = 1024
            
            if total_data_bits <= max_n:
                self._code_n = self._n
                self._code_k = self._k
                self._polar_num_blocks = 1
                self._polar_pad_len = 0
            else:
                self._polar_num_blocks = total_data_bits // max_n  # ceil division
                total_n = self._polar_num_blocks * max_n
                self._polar_pad_len = total_data_bits - total_n
                self._code_k = int(max_n * self.config.coderate)
                self._code_n = max_n
            
            print(f"Num data position = {self._n}, Blocks = {self._polar_num_blocks}, Pad = {self._polar_pad_len}, CL = {self._code_n}")
            
            # single encoder/decoder for all blocks
            self._encoder = Polar5GEncoder(self._code_k, self._code_n)
            self._decoder = Polar5GDecoder(
                self._encoder,  # connect the Polar decoder to the encoder
                "SCL",         # can be also "SC" or "BP"
                8             # list size for SCL decoder
            )
        elif self.config.code == 'turbo':
            # Turbo segmentation parameters
            if getattr(self.config, 'max_n', None) is not None:
                max_n = self.config.max_n
            else:
                max_n = int(6144 / self.config.coderate)
            if total_data_bits <= max_n:
                self._code_n = self._n
                self._code_k = self._k
                self._turbo_num_blocks = 1
                self._turbo_pad_len = 0
            else:
                self._turbo_num_blocks = (total_data_bits + max_n - 1) // max_n  # ceil division
                total_n = self._turbo_num_blocks * max_n
                self._turbo_pad_len = total_n - total_data_bits
                self._code_k = int(max_n * self.config.coderate)
                self._code_n = max_n
            
            print(f"Num data position = {self._n}, Blocks = {self._turbo_num_blocks}, Pad = {self._turbo_pad_len}, CL = {self._code_n}")
            
            # single encoder/decoder for all blocks
            self._encoder = TurboEncoder(self._code_k, self._code_n)
            self._decoder = TurboDecoder(
                encoder=self._encoder,
                num_iter=8,  # Number of iterations for the turbo decoder
                hard_out=True
            )
        elif self.config.code == 'none':
            self._encoder = tf.identity
            self._decoder = tf.identity
            self._code_k = self._n 
            self._code_n = self._n


    def __getattribute__(self, name):
        """Custom attribute lookup that handles delegation properly"""
        # First try to get the attribute from this class
        try:
            # Use object's __getattribute__ to avoid recursion
            return object.__getattribute__(self, name)
        except AttributeError:
            # If not found, then check if it's in ofdmsim
            # We need to get ofdmsim first using object.__getattribute__
            ofdmsim = object.__getattribute__(self, 'ofdmsim')
            if hasattr(ofdmsim, name):
                return getattr(ofdmsim, name)
            # If not found in either place, raise AttributeError
            raise AttributeError(f"Neither '{self.__class__.__name__}' nor 'OFDMSimulation' has attribute '{name}'")

    def call(self, batch_size, ebno_db):
        # Create the model with the current batch size and ebno_db
        if self.config.training:
            c = self._binary_source([batch_size, 1, 1, self._n])
            outputs = self.ofdmsim(c, ebno_db)
            llr = outputs['llr']
            bce = tf.nn.sigmoid_cross_entropy_with_logits(c, llr)
            bce = tf.reduce_mean(bce)
            rate = tf.constant(1.0, tf.float32) - bce / tf.math.log(2.)
            return rate
        
        # Inference with coded blocks.
        if self.config.code == 'ldpc':
            b = self._binary_source([batch_size * self._ldpc_num_blocks, 1, 1, self._code_k])
            c = self._encoder(b)
            coded_bits = tf.reshape(c, [batch_size, 1, 1, self._code_n * self._ldpc_num_blocks])

            if self._ldpc_pad_len > 0:
                padding = tf.zeros([batch_size, 1, 1, self._ldpc_pad_len], dtype=coded_bits.dtype)
                coded_bits = tf.concat([coded_bits, padding], axis=-1)
            outputs = self.ofdmsim(coded_bits, ebno_db)
            llr = outputs['llr']
            llr = llr[:, :, :, :self._ldpc_num_blocks*self._code_n]
            llr = tf.reshape(llr, [batch_size*self._ldpc_num_blocks, 1, 1, self._code_n])
            b_hat = self._decoder(llr)
            # b_hat = tf.reshape(b_hat, [batch_size, 1, 1, self._code_k * self._ldpc_num_blocks])
            return b, b_hat
        elif self.config.code == 'polar':
            b = self._binary_source([batch_size * self._polar_num_blocks, 1, 1, self._code_k])
            c = self._encoder(b)
            coded_bits = tf.reshape(c, [batch_size, 1, 1, self._code_n * self._polar_num_blocks])
            
            if self._polar_pad_len > 0:
                padding = tf.zeros([batch_size, 1, 1, self._polar_pad_len], dtype=coded_bits.dtype)
                coded_bits = tf.concat([coded_bits, padding], axis=-1)
            
            outputs = self.ofdmsim(coded_bits, ebno_db)
            llr = outputs['llr']
            llr = llr[:, :, :, :self._polar_num_blocks*self._code_n]
            llr = tf.reshape(llr, [batch_size*self._polar_num_blocks, 1, 1, self._code_n])
            
            b_hat = self._decoder(llr)
            b_hat = tf.reshape(b_hat, [batch_size, 1, 1, self._code_k * self._polar_num_blocks])
            
            return b, b_hat
        elif self.config.code == 'turbo':
            b = self._binary_source([batch_size * self._turbo_num_blocks, 1, 1, self._code_k])
            c = self._encoder(b)
            coded_bits = tf.reshape(c, [batch_size, 1, 1, self._code_n * self._turbo_num_blocks])
            
            if self._turbo_pad_len > 0:
                padding = tf.zeros([batch_size, 1, 1, self._turbo_pad_len], dtype=coded_bits.dtype)
                coded_bits = tf.concat([coded_bits, padding], axis=-1)
            
            outputs = self.ofdmsim(coded_bits, ebno_db)
            llr = outputs['llr']
            llr = llr[:, :, :, :self._turbo_num_blocks*self._code_n]
            llr = tf.reshape(llr, [batch_size*self._turbo_num_blocks, 1, 1, self._code_n])
            
            b_hat = self._decoder(llr)
            b_hat = tf.reshape(b_hat, [batch_size, 1, 1, self._code_k * self._turbo_num_blocks])
            
            return b, b_hat
        elif self.config.code == 'none':
            c = self._binary_source([batch_size, 1, 1, self._n])
            outputs = self.ofdmsim(c, ebno_db)
            llr = outputs['llr']
            c_hat = 0.5 + 0.5 * tf.sign(llr)
            return c, c_hat
        else:
            b = self._binary_source([batch_size, 1, 1, self._code_k])
            c = self._encoder(b)
            outputs = self.ofdmsim(c, ebno_db)
            llr = outputs['llr']
            b_hat = self._decoder(llr)
            return b, b_hat