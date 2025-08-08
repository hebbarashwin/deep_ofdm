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
from sionna.fec.ldpc.encoding import LDPC5GEncoder
from sionna.fec.ldpc.decoding import LDPC5GDecoder
from sionna.utils.metrics import compute_ber
from tensorflow.keras.optimizers.schedules import ExponentialDecay
from neural_mod import OFDMSimulation, OFDMConfig, SimulationWrapper
from dataclasses import fields

def get_args():
    def int_list(arg):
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
    # Random seed
    parser.add_argument('--random_seed', type=int, default=None,
                        help="Random seed for reproducibility.")
    # Training/inference mode and learning parameters
    parser.add_argument('--gpu', type=int, default=0,
                        help="GPU id")

    parser.add_argument('--inference_ebno_min', type=float, default=-0.0,
                        help="Minimum Eb/No (dB) for inference.")
    parser.add_argument('--inference_ebno_max', type=float, default=14.0,
                        help="Maximum Eb/No (dB) for inference.")
    parser.add_argument('--inference_ebno_step', type=float, default=2.0,
                        help="Step for Eb/No (dB) in inference.")
    parser.add_argument('--channel_model', type=str, default="cdl", choices=['cdl', 'tdl', 'awgn'],
                        help="CDL/TDL/AWGN")
    parser.add_argument('--channel_type', type=str, default="C",
                        help="CDL model to use.")
    parser.add_argument('--quantized_bps', type=int, default=None,
                        help="CDL model to use.")
    parser.add_argument('--code', type=str, default='ldpc',
                        help='what channel coding scheme to use')
    parser.add_argument('--coderate', type=float, default=0.5,
                        help="Coderate for LDPC code.")
    parser.add_argument('--max_n', type=int, default=None,
                        help="Coderate for LDPC code.")
    # Inference sim_ber parameters
    parser.add_argument('--inference_batch_size', type=int, default=512,
                        help="Batch size for inference simulation.")
    parser.add_argument('--max_mc_iter', type=int, default=1000,
                        help="Maximum Monte Carlo iterations for inference.")
    parser.add_argument('--num_target_block_errors', type=int, default=100,
                        help="Number of target block errors for inference.")
    parser.add_argument('--target_bler', type=float, default=1e-3,
                        help="Target BLER for inference.")
    parser.add_argument('--inf_speed', type=float, default=20.0,
                    help="Infinite speed for inference (m/s).")
    parser.add_argument('--num_subcarriers', type=int, default=None,
                    help="Number of subcarriers.")
    parser.add_argument('--num_bits_per_symbol', type=int, default=None,
                    help="Modulation order.")
    parser.add_argument('--only_args', type=str2bool, default=False,
                        help="Print only the arguments and exit.")
    
    parser.add_argument('--no_neural', type=str2bool, default=False,
                        help="Do not test neural receiver.")
    parser.add_argument('--no_baselines', type=str2bool, default=False,
                        help="Do not test baselines.")
    parser.add_argument('--debug', type=str2bool, default=False,
                        help="Use eager mode?")
    
    parser.add_argument('--results_folder', type=str, default="results_precoding2",
                        help="Base folder for results.")
    # parser.add_argument('--test_h', type=str, default=None,
    #                     help="h for testing.")
    # parser.add_argument('--sanity', action='store_true',
    #                     help="No guard and DC")
    # parser.add_argument('--no_pilot', action='store_true',
    #                     help="No guard and DC")
    args = parser.parse_args()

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

def run_ofdm_inference(
    args,
    config_file: str,
    model_weights_path: str,
    no_neural: bool = False,
    no_baselines: bool = False,
):
    BER = {}
    BLER = {}
    results_folder = os.path.join(args.results_folder, args.experiment_name)

    ebno_dbs = np.arange(args.inference_ebno_min, args.inference_ebno_max + 1, args.inference_ebno_step)

    # Load config and update with args overrides
    with open(config_file, 'r') as f:
        json_string = f.read()
    ofdm_config = OFDMConfig.from_json(json_string)

    overrides = {
        k: getattr(args, k)
        for k, v in vars(args).items()
        if v is not None and hasattr(ofdm_config, k)
    }

    # 2) print what you’re about to override, then apply it
    for field, new_val in overrides.items():
        old_val = getattr(ofdm_config, field)
        print(f"Overriding ofdm_config.{field}: {old_val} -> {new_val}")
        setattr(ofdm_config, field, new_val)

    ofdm_config.channel_model = args.channel_model
    ofdm_config.channel_type = args.channel_type
    ofdm_config.max_speed = args.inf_speed
    ofdm_config.min_speed = args.inf_speed
    if args.quantized_bps is not None:
        ofdm_config.quantized_bps = args.quantized_bps

    if ofdm_config.precoder_mode != "zf":
        if not no_neural:
            ofdm_config.system = "neural-receiver"
            ofdm_config.training = False

            ofdm_model = OFDMSimulation(ofdm_config)
            model = SimulationWrapper(ofdm_model)

            # Run one dummy inference to initialize model
            model(1, tf.constant(10.0, tf.float32))

            if os.path.exists(model_weights_path):
                with open(model_weights_path, 'rb') as f:
                    weights = pickle.load(f)
                model.set_weights(weights)
                print(f"Loaded weights from {model_weights_path}")
                time.sleep(5)
            else:
                print("Skipping loading neural nets.")
                print(f"{model_weights_path} not found.")
                time.sleep(5)

            # Plot the constellation
            constellation_fig = model._mapper.constellation.show()
            constellation_fig.savefig(os.path.join(args.results_folder, f"constellation.pdf"))

            print("STARTING TESTING [NEURAL RECEIVER]")
            ber, bler = sim_ber(model, ebno_dbs,
                                batch_size=args.inference_batch_size,
                                max_mc_iter=args.max_mc_iter,
                                num_target_block_errors=args.num_target_block_errors,
                                target_bler=args.target_bler)

            BER['neural-receiver'] = ber.numpy()
            BLER['neural-receiver'] = bler.numpy()

    if not no_baselines:
        # for system in ["baseline-perfect-csi", "baseline-ls-estimation", "baseline-lmmse-estimation"]:
        for system in ["baseline-ls-estimation", "baseline-perfect-csi"]:

            # if ofdm_config.precoder_mode == "sip":
            #     # Skip the baseline if the precoder mode is SIP
            #     continue
            if system in ["baseline-ls-estimation", "baseline-lmmse-estimation"] and len(ofdm_config.pilot_loc) == 0:
                # Skip the LS estimation if no pilot locations are defined
                continue

            ofdm_config.system = system
            ofdm_config.training = False

            ofdm_model = OFDMSimulation(ofdm_config)
            model = SimulationWrapper(ofdm_model)

            print(f"STARTING TESTING [{system.upper()}]")
            ber, bler = sim_ber(model, ebno_dbs,
                                batch_size=args.inference_batch_size,
                                max_mc_iter=args.max_mc_iter,
                                num_target_block_errors=args.num_target_block_errors,
                                target_bler=args.target_bler)

            BER[system] = ber.numpy()
            BLER[system] = bler.numpy()

    # Plot BLER curves
    plt.figure(figsize=(10, 6))
    try:
        plt.semilogy(ebno_dbs, BLER['baseline-perfect-csi'], 'o-', c='C0', label='Baseline - Perfect CSI')
        plt.semilogy(ebno_dbs, BLER['baseline-ls-estimation'], 'x--', c='C1', label='Baseline - LS Estimation')
    except KeyError:
        pass

    try:
        plt.semilogy(ebno_dbs, BLER['neural-receiver'], 's-.', c='C2', label='Neural Receiver')
    except KeyError:
        pass

    plt.xlabel(r"$E_b/N_0$ (dB)")
    plt.ylabel("BLER")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()

    plot_name = f"{ofdm_config.precoder_mode}_{args.channel_model}_{args.channel_type}_{args.inf_speed}{f'_q{args.quantized_bps}' if args.quantized_bps is not None else ''}_{args.code}_r{args.coderate}{'_n' + str(args.max_n) if args.max_n is not None else ''}"
    plot_path = os.path.join(results_folder, f"{plot_name}.pdf")
    plt.savefig(plot_path)

    # Save text summary
    print("EB/N0 (dB):", list(ebno_dbs))
    print("BER:", {key: list(value) for key, value in BER.items()})
    print("BLER:", {key: list(value) for key, value in BLER.items()})

    logging.info("EB/N0 (dB): %s", list(ebno_dbs))
    logging.info("BER: %s", {key: list(value) for key, value in BER.items()})
    logging.info("BLER: %s", {key: list(value) for key, value in BLER.items()})

    save_path = os.path.join(results_folder, f"{plot_name}.txt")
    with open(save_path, "w") as f:
        f.write("EB/N0 (dB): " + str(list(ebno_dbs)) + "\n")
        f.write("BER:\n")
        for key, value in BER.items():
            f.write(f"{key}: {list(value)}\n")
        f.write("BLER:\n")
        for key, value in BLER.items():
            f.write(f"{key}: {list(value)}\n")

    print(f"Results saved to {save_path}")
    return BER, BLER

if __name__ == "__main__":

    args = get_args()
    if args.debug:
        tf.config.run_functions_eagerly(True)
    else:
        tf.config.run_functions_eagerly(False)
    
    # Set random seed for reproducibility
    if args.random_seed is not None:
        sionna.config.seed = args.random_seed

    
    results_folder = os.path.join(args.results_folder, args.experiment_name)
    config_file = os.path.join(results_folder, "config.json")
    args_file = os.path.join(results_folder, "args.txt")

    # Create logs folder inside results_folder
    log_dir = os.path.join(results_folder, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # Configure logging
    # params = f"qam_{args.num_bits_per_symbol}_rate_{args.coderate}_{args._{args.cdl_model}_speed_{args.min_speed}_{args.max_speed}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # log_file = os.path.join(log_dir, f"log_{params}_{args.inf_speed}_{timestamp}.txt")
    log_file = os.path.join(log_dir, f"log_inf.txt")

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[
                            logging.FileHandler(log_file),
                            logging.StreamHandler()
                        ])

    # Log the script start
    logging.info("Script started.")

    weights_folder = os.path.join(results_folder, "weights")
    os.makedirs(weights_folder, exist_ok=True)

    model_weights_path = os.path.join(weights_folder, "latest_model.h5")  # Location to save the neural receiver weights once training is done

    start = time.time()

    if args.only_args:
        # return args
        import sys
        sys.exit(0)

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
        no_neural=args.no_neural,
        no_baselines=args.no_baselines,
    )
    # BER = {}
    # BLER = {}

    # ebno_dbs = np.arange(args.inference_ebno_min, args.inference_ebno_max+1, args.inference_ebno_step)

    # with open(config_file, 'r') as f:
    #     json_string = f.read()
    # ofdm_config = OFDMConfig.from_json(json_string)
    # ofdm_config.channel_model = args.channel_model
    # ofdm_config.channel_type = args.channel_type
    # ofdm_config.max_speed = args.inf_speed
    # ofdm_config.min_speed = args.inf_speed

    # if ofdm_config.precoder_mode != "zf":
    #     if not args.no_neural:
    #         ofdm_config.system = "neural-receiver"
    #         ofdm_config.training = False  # Set training mode
    #         # modelforsim = ModelForSim(ofdm_config)
    #         # model = modelforsim.ofdmsim
    #         # model_call = modelforsim.call
    #         ofdm_model = OFDMSimulation(ofdm_config)
    #         model = SimulationWrapper(ofdm_model)
            
    #         # Run one inference to build the layers and load the weights
    #         model(1, tf.constant(10.0, tf.float32))

    #         if os.path.exists(model_weights_path):
    #             with open(model_weights_path, 'rb') as f:
    #                 weights = pickle.load(f)
    #             model.set_weights(weights)
    #             print(f"Loaded weights from {model_weights_path}")
    #             time.sleep(5)
    #         else:
    #             print("Skipping loading neural nets.")
    #             print(f"{model_weights_path} not found.")
    #             time.sleep(5)

    #         # plot the constellation
    #         constellation_fig = model._mapper.constellation.show()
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
    #     ofdm_config.system = "baseline-perfect-csi"
    #     ofdm_config.training = False  # Set training mode
    
    #     ofdm_model = OFDMSimulation(ofdm_config)
    #     model = SimulationWrapper(ofdm_model)
        
    #     ber, bler = sim_ber(model, ebno_dbs,
    #                         batch_size=args.inference_batch_size,
    #                         max_mc_iter=args.max_mc_iter,
    #                         num_target_block_errors=args.num_target_block_errors,
    #                         target_bler=args.target_bler)
    #     BER['baseline-perfect-csi'] = ber.numpy()
    #     BLER['baseline-perfect-csi'] = bler.numpy()

    #     # LS estimation
    #     ofdm_config.system = "baseline-ls-estimation"
    #     ofdm_config.training = False  # Set training mode

    #     ofdm_model = OFDMSimulation(ofdm_config)
    #     model = SimulationWrapper(ofdm_model)
    #     # model = modelforsim.ofdmsim
    #     # model_call = modelforsim.call
        
    #     ber, bler = sim_ber(model, ebno_dbs,
    #                         batch_size=args.inference_batch_size,
    #                         max_mc_iter=args.max_mc_iter,
    #                         num_target_block_errors=args.num_target_block_errors,
    #                         target_bler=args.target_bler)
    #     BER['baseline-ls-estimation'] = ber.numpy()
    #     BLER['baseline-ls-estimation'] = bler.numpy()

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

    # plt.savefig(os.path.join(results_folder, f"{args.channel_model}_{args.channel_type}_{args.inf_speed}.pdf"))

    # # Print the results for easy copying to a notebook
    # print("EB/N0 (dB):", list(ebno_dbs))
    # print("BER:", {key: list(value) for key, value in BER.items()})
    # print("BLER:", {key: list(value) for key, value in BLER.items()})

    # logging.info("EB/N0 (dB): %s", list(ebno_dbs))
    # logging.info("BER: %s", {key: list(value) for key, value in BER.items()})
    # logging.info("BLER: %s", {key: list(value) for key, value in BLER.items()})

    # save_path = os.path.join(results_folder, f"{args.channel_model}_{args.channel_type}_{args.inf_speed}.txt")

    # with open(save_path, "w") as f:
    #     f.write("EB/N0 (dB): " + str(list(ebno_dbs)) + "\n")
    #     f.write("BER:\n")
    #     for key, value in BER.items():
    #         f.write(f"{key}: {list(value)}\n")
    #     f.write("BLER:\n")
    #     for key, value in BLER.items():
    #         f.write(f"{key}: {list(value)}\n")

    # print(f"Results saved to {save_path}")