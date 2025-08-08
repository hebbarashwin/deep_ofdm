import os
import io
import time
import pickle
import logging
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm
import argparse

import tensorflow as tf
tf.get_logger().setLevel('ERROR')
tf.config.run_functions_eagerly(False)  # Enable graph mode by default

# Configure the notebook to use only a single GPU and allocate only as much memory as needed
# For more details, see https://www.tensorflow.org/guide/gpu

# Pre-parse GPU argument before importing TensorFlow
pre_parser = argparse.ArgumentParser(add_help=False)
pre_parser.add_argument('--gpu', type=int, default=0, help="GPU id")
pre_args, _ = pre_parser.parse_known_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(pre_args.gpu)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

import sionna
from sionna.utils import sim_ber
from sionna.utils import BinarySource
from sionna.utils.metrics import compute_ber
from tensorflow.keras.optimizers.schedules import ExponentialDecay
from neural_mod import OFDMSimulation, OFDMConfig, SimulationWrapper
from inference import run_ofdm_inference
from dataclasses import fields


def get_args():
    def int_list(arg):
        if len(arg) == 0:
            return []
        return [int(x) for x in arg.split(',')]
    
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="OFDM SISO simulation with neural receiver and baseline receivers using argparse.")
    
    # Add an experiment name argument
    parser.add_argument('-id', '--experiment_name', type=str, default=None,
                    help="Name of the experiment (defaults to auto-generated)")
        # Add a config file option
    parser.add_argument('--config_file', type=str, default=None,
                    help="Load parameters from config file (overrides command line args)")


    
    # Training/inference mode and learning parameters
    parser.add_argument('--gpu', type=int, default=0,
                        help="GPU id")
    parser.add_argument('--training', type = str2bool, default=False,
                        help="Run the training phase if specified.")
    parser.add_argument('-nsteps', '--num_training_iterations', type=int, default=100000,
                        help="Number of training iterations.")
    parser.add_argument('--training_batch_size', type=int, default=128,
                        help="Training batch size.")
    parser.add_argument('-joint', '--joint_training', type = str2bool, default=True,
                        help="Run the training phase if specified.")
    parser.add_argument('-lr', '--initial_learning_rate', type=float, default=1e-3,
                        help="Initial learning rate.")
    parser.add_argument('-txlr', '--tx_initial_learning_rate', type=float, default=1e-3,
                        help="Initial learning rate.")
    parser.add_argument('--rx_iters', type=int, default=500,
                        help="Number of iterations for the receiver.")
    parser.add_argument('--tx_iters', type=int, default=50,
                        help="Number of iterations for the transmitter.")
    parser.add_argument('--decay_steps', type=int, default=10000,
                        help="Decay steps for learning rate.")
    parser.add_argument('--decay_rate', type=float, default=0.9,
                        help="Decay rate for learning rate.")
    parser.add_argument('--num_vals', type=int, default=5,
                        help="Number of validation points.")
    parser.add_argument('--loss', type=str, default="bce", choices=["bce", "papr"], 
                        help="Loss function to use (bce/papr).")
    parser.add_argument('--papr_lambda', type=float, default=None, 
                        help="PAPR lambda for the loss function.")
    # Simulation parameters
    parser.add_argument('--sim_domain', type=str, default="time", choices=['time', 'freq'],
                        help="Simulation domain (time/freq).")
    parser.add_argument('--precoder_mode', type=str, default="nrx", #choices=["nrx", "nm"],
                        help="Precoding scheme (nrx/nm).")
    parser.add_argument('--modulation', type=str, default="qam", choices = ["qam", "neural", "custom", "psk", "dpsk", "index"],
                        help="Modulation scheme (qam/neural).")
    parser.add_argument('--coderate', type=float, default=0.5,
                        help="Coderate for LDPC code.")
    parser.add_argument('--max_n', type=int, default=None,
                        help="Coderate for LDPC code.")
    parser.add_argument('--num_bits_per_symbol', type=int, default=6,
                        help="Number of bits per symbol.")
    parser.add_argument('--min_speed', type=float, default=0.0,
                        help="Minimum speed (m/s).")
    parser.add_argument('--max_speed', type=float, default=60.0,
                        help="Maximum speed (m/s).")
    parser.add_argument('--inf_speed', type=float, default=40.0,
                        help="Infinite speed for inference (m/s).")
    parser.add_argument('--channel_model', type=str, default="cdl", choices=['cdl', 'tdl', 'awgn'],
                        help="CDL/TDL/AWGN")
    parser.add_argument('--channel_type', type=str, default="C",
                        help="CDL model to use.")
    parser.add_argument('--code', type=str, default='ldpc',
                        help='what channel coding scheme to use')
    # parser.add_argument('--direction', type=str, default="downlink",
    #                     help="Transmission direction (uplink/downlink).")
    parser.add_argument('--delay_spread', type=float, default=100e-9,
                        help="Nominal delay spread (s).")
    # parser.add_argument('--perfect_csi', type=bool, default=False,
    #                     help="Use perfect CSI (True/False).")
    parser.add_argument('-cp', '--cyclic_prefix_length', type=int, default=6,
                        help="Cyclic prefix length.")
    parser.add_argument('--pilot_loc', type=int_list, default=None,
                        help="Comma-separated list of pilot OFDM symbol indices.")
    parser.add_argument('--num_guard_carriers', type=int_list, default=[0,0],
                    help="Comma-separated list of pilot OFDM symbol indices.")
    parser.add_argument('--dc_null', type=str2bool, default=False,
                        help="Use DC nulling.")
    parser.add_argument('--num_ofdm_symbols', type=int, default=14, 
                        help="Number of OFDM symbols.")
    parser.add_argument('--num_subcarriers', type=int, default=128,
                        help="Number of subcarriers.")
    parser.add_argument('--subcarrier_spacing', type=float, default=15e3,
                        help="Subcarrier spacing (Hz).")
    # parser.add_argument("--ul_center_frequency", type=float, default=1.91e9,
    #                     help="Uplink center frequency")
    # parser.add_argument("--dl_center_frequency", type=float, default=2.11e9,
    #                     help="Downlink center frequency")
    parser.add_argument("--carrier_frequency", type=float, default=2.6e9,
                        help="Downlink center frequency")
    # parser.add_argument('--num_delay', type=int, default=2,
    #                     help="Number of delay slots for CSI.")


    # Neural receiver parameter
    parser.add_argument('-ncc', '--num_conv_channels', type=int, default=64,
                        help="Number of convolutional channels in the neural receiver.")
    parser.add_argument('-txcc', '--tx_num_conv_channels', type=int, default=None,
                        help="Number of convolutional channels in the neural precoder.")
    parser.add_argument('--num_layers', type=int, default=4,
                        help="Number of residual blocks in the neural receiver.")
    parser.add_argument('--tx_num_layers', type=int, default=None,
                        help="Number of residual blocks in the neural precoder.")
    parser.add_argument('--rx_csi', type=str2bool, default=False,
                    help="Use perfect csi in neural rx.")
    parser.add_argument('--norm_type', type=str, default = 'full', choices = ['full', 'channel'],
                    help="Use perfect csi in neural rx.")
    parser.add_argument('--kernel_size', type=int, default=None,
                    help="Infinite speed for inference (m/s).")
    
    parser.add_argument('--include_pilot', type=str2bool, default=None,
                        help="include pilot in x_rg_eff.")
    parser.add_argument('--sip_include_pilot', type=str2bool, default=True,
                        help="include pilot in sip neural rx.")
    parser.add_argument('--gaussian_sigma', type=float, default=1.0,
                        help="What sigma to use for Gaussian?")
    parser.add_argument('--finetune', type=str, default=None, choices=['tx_only', 'rx_only'],
                        help="Number of bits per symbol.")
    parser.add_argument('--permute_grid', type=str2bool, default=False,
                        help="Sanity exp.")
    parser.add_argument('--experiment', type=str, default="default",
                        help="Base folder for results.")

    # Random seed
    parser.add_argument('--random_seed', type=int, default=-1,
                        help="Random seed for reproducibility.")

    # Eb/No simulation parameters for training validation and inference
    parser.add_argument('--load_path', type=str, default=None,
                        help="Path to load the model weights from.")
    parser.add_argument('--training_ebno_min', type=float, default=0.0,
                        help="Minimum Eb/No (dB) for training validation.")
    parser.add_argument('--training_ebno_max', type=float, default=20.0,
                        help="Maximum Eb/No (dB) for training validation.")
    parser.add_argument('--training_ebno_step', type=float, default=4.0,
                        help="Step for Eb/No (dB) in training validation.")
    parser.add_argument('--ebno', type=float, default=8.0,
                        help="Minimum Eb/No (dB) for training validation.")
    parser.add_argument('--inference_ebno_min', type=float, default=-0.0,
                        help="Minimum Eb/No (dB) for inference.")
    parser.add_argument('--inference_ebno_max', type=float, default=20.0,
                        help="Maximum Eb/No (dB) for inference.")
    parser.add_argument('--inference_ebno_step', type=float, default=2.0,
                        help="Step for Eb/No (dB) in inference.")

    # Inference sim_ber parameters
    parser.add_argument('--inference_batch_size', type=int, default=512,
                        help="Batch size for inference simulation.")
    parser.add_argument('--max_mc_iter', type=int, default=1000,
                        help="Maximum Monte Carlo iterations for inference.")
    parser.add_argument('--num_target_block_errors', type=int, default=100,
                        help="Number of target block errors for inference.")
    parser.add_argument('--target_bler', type=float, default=1e-3,
                        help="Target BLER for inference.")

    parser.add_argument('--quantized_bps', type=int, default=None,
                        help="Cyclic prefix length.")
    
    # Results and logging parameters
    parser.add_argument('--results_folder', type=str, default="results_precoding2",
                        help="Base folder for results.")
    
    parser.add_argument('--only_args', type=str2bool, default=False,
                        help="Print only the arguments and exit.")
    
    # parser.add_argument('--no_neural', action='store_true',
    #                     help="Do not test neural receiver.")
    # parser.add_argument('--no_baselines', action='store_true',
    #                     help="Do not test baselines.")
    parser.add_argument('--debug', type=str2bool, default=False,
                        help="Use eager mode?")
    parser.add_argument('--overwrite', type=str2bool, default=False,
                        help="Use eager mode?")

    parser.add_argument('--models', type=str, default="end", choices=["cnn", "attention", "end"],
                        help="Base folder for results.")
    # parser.add_argument('--test_h', type=str, default=None,
    #                     help="h for testing.")
    # parser.add_argument('--sanity', action='store_true',
    #                     help="No guard and DC")
    # parser.add_argument('--no_pilot', action='store_true',
    #                     help="No guard and DC")
    args = parser.parse_args()
    if args.pilot_loc is None:
        args.pilot_loc = []
    return args 

def create_config_from_args(args):
    # Create a dictionary from args
    args_dict = vars(args)
    
    # Get all field names from OFDMConfig
    config_fields = [field.name for field in fields(OFDMConfig)]
    
    # Filter args to only include keys that exist in OFDMConfig
    filtered_args = {k: v for k, v in args_dict.items() if k in config_fields}

    # Create and return config with filtered arguments
    return OFDMConfig(**filtered_args)

if __name__ == "__main__":


    args = get_args()
    if args.debug:
        tf.config.run_functions_eagerly(True)
    else:
        tf.config.run_functions_eagerly(False)
    
    # Set random seed for reproducibility
    if args.random_seed >= 0:
        sionna.config.seed = args.random_seed

    if args.experiment_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.experiment_name = f"{args.precoder_mode}_nsc{args.num_subcarriers}_spa{int(args.subcarrier_spacing)/1000}_{int(args.delay_spread * 1e9)}_{timestamp}"
        print("Experiment name not provided. Using default.")
        print(f"Experiment name: {args.experiment_name}") 
        # experiment_name = f"{args.precoder_mode}_{args.}_{args.cdl_model}_speed_{args.min_speed}_{args.max_speed}"

    results_folder = os.path.join(args.results_folder, args.experiment_name)
    try:
        os.makedirs(results_folder, exist_ok=args.overwrite)
    except FileExistsError:
        print(f"Results folder {results_folder} already exists. Exiting.")
        exit(1)
    # Create logs folder inside results_folder
    log_dir = os.path.join(results_folder, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # Configure logging
    # params = f"qam_{args.num_bits_per_symbol}_rate_{args.coderate}_{args._{args.cdl_model}_speed_{args.min_speed}_{args.max_speed}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # log_file = os.path.join(log_dir, f"log_{params}_{args.inf_speed}_{timestamp}.txt")
    log_file = os.path.join(log_dir, f"log.txt")

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[
                            logging.FileHandler(log_file),
                            logging.StreamHandler()
                        ])

    # Log the script start
    logging.info("Script started.")

    ############################################
    ## Training configuration
    num_training_iterations = args.num_training_iterations + 1  # To include the last iteration
    num_vals = args.num_vals  # Number of validation points
    training_batch_size = args.training_batch_size  # Training batch size

    ############################################

    weights_folder = os.path.join(results_folder, "weights")
    os.makedirs(weights_folder, exist_ok=True)

    model_weights_path = os.path.join(weights_folder, "latest_model.h5")  # Location to save the neural receiver weights once training is done

    start = time.time()

    if args.only_args:
        # return args
        import sys
        sys.exit(0)
    
    # Training phase
    if args.training:
        # Create the OFDM configuration
        ofdm_config = create_config_from_args(args)
        ofdm_config.system = "neural-receiver"
        ofdm_config.training = True  # Set training mode

        model = OFDMSimulation(ofdm_config)

        # save config in the results folder
        config_file = os.path.join(results_folder, "config.json")
        with open(config_file, "w") as f:
            # save ofdm_config
            f.write(ofdm_config.to_json())
        # Save the args in the results folder
        args_file = os.path.join(results_folder, "args.txt")

        if args.load_path is not None:
            # Load the model weights
            with open(args.load_path, 'rb') as f:
                weights = pickle.load(f)
            binary_source = BinarySource()
            n = model._n
            c = binary_source([1, 1, 1, n])
            # Run one dummy inference to initialize model
            model(c, tf.constant(10.0, tf.float32))
            model.set_weights(weights)
            print(f"Loaded weights from {args.load_path}")

        with open(args_file, "w") as f:
            for key, value in vars(args).items():
                f.write(f"{key}: {value}\n")
        # Save the args in the results folder
        print(f"Saved config to {config_file}")

        if args.finetune == 'rx_only':
            model._neural_precoder.trainable = False 
        elif args.finetune == 'tx_only':
            model._neural_receiver.trainable = False 
            


        binary_source = BinarySource()
        n = model._n

        if args.joint_training:
        # Create the schedule
            lr_schedule = ExponentialDecay(
                args.initial_learning_rate,
                decay_steps=args.decay_steps,
                decay_rate=args.decay_rate,
                staircase=True  # Discrete step-wise decay (vs. smooth)
            )
            optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
        else:
            # 1) Build two optimizers
            rx_lr_schedule = ExponentialDecay(
                args.initial_learning_rate,
                decay_steps=args.decay_steps,
                decay_rate=args.decay_rate,
                staircase=True  # Discrete step-wise decay (vs. smooth)
            )
            tx_lr_schedule = ExponentialDecay(
                args.tx_initial_learning_rate,
                decay_steps=args.decay_steps,
                decay_rate=args.decay_rate,
                staircase=True  # Discrete step-wise decay (vs. smooth)
            )
            opt_rx = tf.keras.optimizers.Adam(learning_rate=rx_lr_schedule)
            opt_tx = tf.keras.optimizers.Adam(learning_rate=tx_lr_schedule)

            # assume `n` is your number of subcarriers, same as in training
            dummy_c  = tf.zeros([1, 1, 1, n], dtype=tf.float32)
            dummy_db = tf.constant(args.training_ebno_min, dtype=tf.float32)

            # This will run through your model once and create all the weights
            _ = model(dummy_c, dummy_db)


            # 2) Split your model’s variables
            # ←– NEW: group by Python id() to avoid any tf.Variable __eq__ calls
            rx_vars = model._neural_receiver.trainable_variables
            # collect their ids
            rx_ids  = {id(v) for v in rx_vars}
            # everything else is tx
            tx_vars = [v for v in model.trainable_variables if id(v) not in rx_ids]


            # 3) Compute one “cycle” length
            cycle_len = args.rx_iters + args.tx_iters
            print("total trainable:", len(model.trainable_weights))
            print("receiver-only   :", len(rx_vars))
            print("transmitter-only:", len(tx_vars))

        if args.loss == "papr":
            initial_papr_lambda = args.papr_lambda/10.0
            final_papr_lambda = args.papr_lambda
            num_papr_iterations = num_training_iterations // 3


        for i in tqdm(range(num_training_iterations)):
            # Sampling a batch of SNRs
            ebno_db = tf.random.uniform(shape=[], minval=args.training_ebno_min, maxval=args.training_ebno_max)
            # Forward pass

            if not args.joint_training:
                step_in_cycle = i % cycle_len
                if step_in_cycle < args.rx_iters:
                    current_vars      = rx_vars
                    current_optimizer = opt_rx
                else:
                    current_vars      = tx_vars
                    current_optimizer = opt_tx
            else:
                # if joint_training=True you just optimize everything
                current_vars      = model.trainable_weights
                current_optimizer = optimizer  # or a single optimizer of your choice

            with tf.GradientTape() as tape:
                # Generate a batch of training data
                c = binary_source([training_batch_size, 1, 1, n])
                outputs = model(c, ebno_db)
                llr = outputs['llr']
                
                # Compute the loss
                bce = tf.nn.sigmoid_cross_entropy_with_logits(c, llr)
                bce = tf.reduce_mean(bce)
                rate = tf.constant(1.0, tf.float32) - bce / tf.math.log(2.)
                # rate = model(training_batch_size, ebno_db)

                # Tensorflow optimizers only know how to minimize loss function.
                # Therefore, a loss function is defined as the additive inverse of the BMD rate
                
                if args.loss == "papr":
                    x_time = outputs['x_time']
                    x_time = tf.reshape(x_time, [training_batch_size, -1])
                    # Calculate mean power per sample
                    mean_power = tf.reduce_mean(tf.abs(x_time)**2, axis=1)
                    # Calculate peak power per sample
                    peak_power = tf.reduce_max(tf.abs(x_time)**2, axis=1)
                    # Calculate PAPR (in linear scale)
                    papr_linear = peak_power / (mean_power + 1e-9)  # Add small constant to prevent division by zero
                    # Convert to dB for better numerical properties (optional)
                    papr_db = 10 * tf.math.log(papr_linear) / tf.math.log(10.0)
                    # Take the mean PAPR across the batch
                    papr_loss = tf.reduce_mean(papr_linear)  # or use papr_db if working in dB scale
                    # Combined loss

                    papr_lambda = final_papr_lambda if i > num_papr_iterations else initial_papr_lambda + (i / num_papr_iterations) * (final_papr_lambda - initial_papr_lambda)
                    loss = -rate + args.papr_lambda * papr_loss
                else:
                    loss = -rate

            # Computing and applying gradients
            # weights = model.trainable_weights
            grads = tape.gradient(loss, current_vars)
            # optimizer.apply_gradients(zip(grads, weights))
            current_optimizer.apply_gradients(zip(grads, current_vars))

            # model summary
            if i == 0:
                model.summary()

                # Create a StringIO object to capture the summary
                stream = io.StringIO()
                model.summary(print_fn=lambda x: stream.write(x + "\n"))
                summary_str = stream.getvalue()

                # Log the summary
                logging.info("\n%s", summary_str)

            # Periodically printing the progress
            if i % 1000 == 0:
                print('Iteration {}/{}  Rate: {:.4f} bit'.format(i, num_training_iterations, rate.numpy()), end='\r')
                if args.loss == 'papr':
                    logging.info('Iteration {}/{}  Rate: {:.4f} bit, PAPR = {}dB'.format(i, num_training_iterations, rate.numpy(), papr_db.numpy().mean()))
                else:
                    logging.info('Iteration {}/{}  Rate: {:.4f} bit'.format(i, num_training_iterations, rate.numpy()))

                # Save the weights in a file
                weights_ = model.get_weights()
                with open(model_weights_path, 'wb') as f:
                    pickle.dump(weights_, f)

                if i % (num_training_iterations // args.num_vals) == 0:
                    current_lr = current_optimizer.learning_rate.numpy()
                    logging.info(f'Step {i}: Learning Rate = {current_lr:.2e}')

                    # plot the constellation
                    constellation_fig = model._mapper.constellation.show()
                    constellation_fig.savefig(os.path.join(results_folder, f"constellation.pdf"))

                    tf.config.run_functions_eagerly(True)
                    model.config.training = False  # Set training mode to False for validation
                    sim_model = SimulationWrapper(model)
                    
                    # Use training Eb/No range from args
                    eb_no_val = np.arange(args.training_ebno_min, args.training_ebno_max, args.training_ebno_step)
                    ber, bler = sim_ber(sim_model,
                                        eb_no_val,
                                        batch_size=256,
                                        max_mc_iter=100,
                                        num_target_block_errors=100,
                                        target_bler=1e-3)
                    # log the results
                    logging.info("EB/N0 (dB): %s", eb_no_val)
                    logging.info("BER: %s", ber.numpy())
                    logging.info("BLER: %s", bler.numpy())

                    model.config.training = True  # Set training mode back to True
                    if not args.debug:
                        tf.config.run_functions_eagerly(False)

    ### Inference ###
    if not args.debug:
        tf.config.run_functions_eagerly(False)  # Enable graph mode
    else:
        tf.config.run_functions_eagerly(True)

    # Run inference
    BER, BLER = run_ofdm_inference(
        args,
        config_file=config_file,
        model_weights_path=model_weights_path,
        no_neural=False,
        no_baselines=False
    )
    # BER = {}
    # BLER = {}

    # ebno_dbs = np.arange(args.inference_ebno_min, args.inference_ebno_max+1, args.inference_ebno_step)

    # if args.precoder_mode != "zf":
    #     if not args.no_neural:
    #         # Neural receiver
    #         # model = Model(domain=args.sim_domain,
    #         #             direction=args.direction,
    #         #             cdl_model=args.cdl_model,
    #         #             delay_spread=args.delay_spread,
    #         #             perfect_csi=args.perfect_csi,
    #         #             min_speed=args.inf_speed,
    #         #             max_speed=None,
    #         #             cyclic_prefix_length=args.cyclic_prefix_length,
    #         #             pilot_ofdm_symbol_indices=args.pilot_loc,
    #         #             carrier_frequency =args.carrier_frequency,
    #         #             subcarrier_spacing=args.subcarrier_spacing,
    #         #             num_subcarriers=args.num_subcarriers,
    #         #             total_num_subcarriers=args.total_num_subcarriers,
    #         #             num_delay=args.num_delay,
    #         #             training=True,
    #         #             system="neural-receiver",
    #         #             in_args = args,)
    #         model = Model(domain=args.sim_domain,
    #                         direction=args.direction,
    #                         cdl_model=args.test_cdl_model,
    #                         delay_spread=args.delay_spread,
    #                         perfect_csi=args.perfect_csi,
    #                         min_speed=args.inf_speed,
    #                         max_speed=None,
    #                         cyclic_prefix_length=args.cyclic_prefix_length,
    #                         pilot_ofdm_symbol_indices=args.pilot_loc,
    #                         carrier_frequency =args.carrier_frequency,
    #                         subcarrier_spacing=args.subcarrier_spacing,
    #                         num_subcarriers=args.num_subcarriers,
    #                         total_num_subcarriers=args.total_num_subcarriers,
    #                         num_delay=args.num_delay,
    #                         system="neural-receiver",
    #                         in_args = args,
    #                         test_h = args.test_h)
    #         # Run one inference to build the layers and load the weights
    #         model(1, tf.constant(10.0, tf.float32))

    #         if os.path.exists(model_weights_path):
    #             with open(model_weights_path, 'rb') as f:
    #                 weights = pickle.load(f)
    #             model.set_weights(weights)
    #             print(f"Loaded weights from {model_weights_path}")
    #             time.sleep(5)
    #         elif os.path.exists(model_weights_path + '.h5'):
    #             with open(model_weights_path + '.h5', 'rb') as f:
    #                 weights = pickle.load(f)
    #             model.set_weights(weights)
    #             print(f"Loaded weights from {model_weights_path + '.h5'}")
    #             time.sleep(5)
    #         else:
    #             print("Skipping loading neural nets.")
    #             print(f"{model_weights_path} not found.")
    #             time.sleep(5)
    #         # try:
    #         #     with open(model_weights_path, 'rb') as f:
    #         #         weights = pickle.load(f)
    #         # except:
    #         #     with open(model_weights_path + '.h5', 'rb') as f:
    #         #         weights = pickle.load(f)
    #         # model.set_weights(weights)

    #         # plot the constellation
    #         try:
    #             constellation_fig = model._mapper.constellation.show()
    #         except:
    #             constellation_fig = model.ofdmsim._mapper.constellation.show()
    #         constellation_fig.savefig(os.path.join(results_folder, f"constellation.pdf"))

    #         print("STARTING TESTING")
    #         ber, bler = sim_ber(model, ebno_dbs,
    #                             batch_size=args.inference_batch_size,
    #                             max_mc_iter=args.max_mc_iter,
    #                             num_target_block_errors=args.num_target_block_errors,
    #                             target_bler=args.target_bler)

    #         BER['neural-receiver'] = ber.numpy()
    #         BLER['neural-receiver'] = bler.numpy()

    # if not args.no_baselines:
    #     # perfect CSI
    #     model = Model(domain=args.sim_domain,
    #                         direction=args.direction,
    #                         cdl_model=args.test_cdl_model,
    #                         delay_spread=args.delay_spread,
    #                         perfect_csi=args.perfect_csi,
    #                         min_speed=args.inf_speed,
    #                         max_speed=None,
    #                         cyclic_prefix_length=args.cyclic_prefix_length,
    #                         pilot_ofdm_symbol_indices=args.pilot_loc,
    #                         carrier_frequency =args.carrier_frequency,
    #                         subcarrier_spacing=args.subcarrier_spacing,
    #                         num_subcarriers=args.num_subcarriers,
    #                         total_num_subcarriers=args.total_num_subcarriers,
    #                         num_delay=args.num_delay,
    #                         system="baseline-perfect-csi",
    #                         in_args = args)
    #     ber, bler = sim_ber(model, ebno_dbs,
    #                         batch_size=args.inference_batch_size,
    #                         max_mc_iter=args.max_mc_iter,
    #                         num_target_block_errors=args.num_target_block_errors,
    #                         target_bler=args.target_bler)
    #     BER['baseline-perfect-csi'] = ber.numpy()
    #     BLER['baseline-perfect-csi'] = bler.numpy()

    #     # LS estimation
    #     if not (args.sanity or args.no_pilot):
    #         model = Model(domain=args.sim_domain,
    #                             direction=args.direction,
    #                             cdl_model=args.test_cdl_model,
    #                             delay_spread=args.delay_spread,
    #                             perfect_csi=args.perfect_csi,
    #                             min_speed=args.inf_speed,
    #                             max_speed=None,
    #                             cyclic_prefix_length=args.cyclic_prefix_length,
    #                             pilot_ofdm_symbol_indices=args.pilot_loc,
    #                             carrier_frequency =args.carrier_frequency,
    #                             subcarrier_spacing=args.subcarrier_spacing,
    #                             num_subcarriers=args.num_subcarriers,
    #                             total_num_subcarriers=args.total_num_subcarriers,
    #                             num_delay=args.num_delay,
    #                             system="baseline-ls-estimation",
    #                             in_args = args)
    #         ber, bler = sim_ber(model, ebno_dbs,
    #                             batch_size=args.inference_batch_size,
    #                             max_mc_iter=args.max_mc_iter,
    #                             num_target_block_errors=args.num_target_block_errors,
    #                             target_bler=args.target_bler)
    #         BER['baseline-ls-estimation'] = ber.numpy()
    #         BLER['baseline-ls-estimation'] = bler.numpy()

    # # Plotting
    # plt.figure(figsize=(10, 6))
    # try:
    #     # Baseline - Perfect CSI
    #     plt.semilogy(ebno_dbs, BLER['baseline-perfect-csi'], 'o-', c='C0', label='Baseline - Perfect CSI')
    #     # Baseline - LS Estimation
    #     plt.semilogy(ebno_dbs, BLER['baseline-ls-estimation'], 'x--', c='C1', label='Baseline - LS Estimation')
    #     # Neural receiver
    # except:
    #     pass
    # try:
    #     plt.semilogy(ebno_dbs, BLER['neural-receiver'], 's-.', c='C2', label='Neural receiver')
    # except:
    #     pass
    # #
    # plt.xlabel(r"$E_b/N_0$ (dB)")
    # plt.ylabel("BLER")
    # plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    # # plt.ylim((1e-4, 1.0))
    # plt.legend()
    # plt.tight_layout(rect=[0, 0, 1, 1])

    # plt.savefig(os.path.join(results_folder, f"{params}{f'_test_{args.test_cdl_model}' if args.cdl_model != args.test_cdl_model else ''}{'_freq_' if args.sim_domain == 'freq' else ''}{f'h_{args.test_h}' if args.test_h is not None else ''}_{args.inf_speed}.pdf"))

    # # Print the results for easy copying to a notebook
    # print("EB/N0 (dB):", list(ebno_dbs))
    # print("BER:", {key: list(value) for key, value in BER.items()})
    # print("BLER:", {key: list(value) for key, value in BLER.items()})

    # logging.info("EB/N0 (dB): %s", list(ebno_dbs))
    # logging.info("BER: %s", {key: list(value) for key, value in BER.items()})
    # logging.info("BLER: %s", {key: list(value) for key, value in BLER.items()})

    # save_path = os.path.join(results_folder, f"{params}{f'_test_{args.test_cdl_model}' if args.cdl_model != args.test_cdl_model else ''}{'_freq_' if args.sim_domain == 'freq' else ''}{f'h_{args.test_h}' if args.test_h is not None else ''}_{args.inf_speed}.txt")

    # with open(save_path, "w") as f:
    #     f.write("EB/N0 (dB): " + str(list(ebno_dbs)) + "\n")
    #     f.write("BER:\n")
    #     for key, value in BER.items():
    #         f.write(f"{key}: {list(value)}\n")
    #     f.write("BLER:\n")
    #     for key, value in BLER.items():
    #         f.write(f"{key}: {list(value)}\n")

    # print(f"Results saved to {save_path}")