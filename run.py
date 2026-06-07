import os
import sys
sys.path.append("..")

import time
import datetime
import argparse
import numpy as np
import pandas as pd
import random
from random import SystemRandom
from sklearn import model_selection

import torch
import torch.nn as nn
import torch.optim as optim

import lib.utils as utils
from lib.parse_datasets import parse_datasets
from model.ManiDF import ManiDF
from model.ManiDF_wo_Step import ManiDF_wo_Step
from model.ManiDF_wo_Var import ManiDF_wo_Var
from model.ManiDF_wo_Step_wo_Var import ManiDF_wo_Step_wo_Var
from lib.evaluation import compute_all_losses, evaluation, evaluation_and_save_predictions

parser = argparse.ArgumentParser('IMTS Forecasting')

parser.add_argument('--state', type=str, default='def')
parser.add_argument('-n',  type=int, default=int(1e8), help="Size of the dataset")
parser.add_argument('--hop', type=int, default=1, help="hops in GNN")
parser.add_argument('--nhead', type=int, default=1, help="heads in Transformer")
parser.add_argument('--tf_layer', type=int, default=1, help="# of layer in Transformer")
parser.add_argument('--nlayer', type=int, default=1, help="# of layer in TSmodel")
parser.add_argument('--epoch', type=int, default=1000, help="training epoches")
parser.add_argument('--patience', type=int, default=10, help="patience for early stop")
parser.add_argument('--history', type=int, default=24, help="number of hours (months for ushcn and ms for activity) as historical window")
parser.add_argument('-ps', '--patch_size', type=float, default=24, help="window size for a patch")
parser.add_argument('--stride', type=float, default=24, help="period stride for patch sliding")
parser.add_argument('--logmode', type=str, default="a", help='File mode of logging.')

parser.add_argument('--lr',  type=float, default=1e-3, help="Starting learning rate.")
parser.add_argument('--w_decay', type=float, default=0.0, help="weight decay.")
parser.add_argument('-b', '--batch_size', type=int, default=32)
parser.add_argument('--dropout', type=float, default=0.1, help="dropout rate")

parser.add_argument('--save', type=str, default='experiments/', help="Path for save checkpoints")
parser.add_argument('--load', type=str, default=None, help="ID of the experiment to load for evaluation. If None, run a new experiment.")
parser.add_argument('--seed', type=int, default=1, help="Random seed")
parser.add_argument('--dataset', type=str, default='physionet', help="Dataset to load. Available: physionet, mimic, ushcn, activity")

# value 0 means using original time granularity, Value 1 means quantization by 1 hour,
# value 0.1 means quantization by 0.1 hour = 6 min, value 0.016 means quantization by 0.016 hour = 1 min
parser.add_argument('--quantization', type=float, default=0.0, help="Quantization on the physionet dataset.")
parser.add_argument('--model', type=str, default='ManiDF', help="Model name")
parser.add_argument('--outlayer', type=str, default='Linear', help="Output layer type")
parser.add_argument('-hd', '--hid_dim', type=int, default=64, help="Number of units per hidden layer")
parser.add_argument('-td', '--te_dim', type=int, default=10, help="Number of units for time encoding")
parser.add_argument('-nd', '--node_dim', type=int, default=10, help="Number of units for node vectors")
parser.add_argument('--gpu', type=str, default='0', help='which gpu to use.')

args = parser.parse_args()
args.npatch = int(np.ceil((args.history - args.patch_size) / args.stride)) + 1

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
file_name = os.path.basename(__file__)[:-3]
args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args.PID = os.getpid()
print("PID, device:", args.PID, args.device)

#####################################################################################################

if __name__ == '__main__':
	utils.setup_seed(args.seed)

	experimentID = args.load
	if experimentID is None:
		experimentID = int(SystemRandom().random()*100000)
	ckpt_path = os.path.join(args.save, "experiment_" + str(experimentID) + '.ckpt')

	input_command = sys.argv
	ind = [i for i in range(len(input_command)) if input_command[i] == "--load"]
	if len(ind) == 1:
		ind = ind[0]
		input_command = input_command[:ind] + input_command[(ind+2):]
	input_command = " ".join(input_command)

	##################################################################
	if args.model in ['ManiDF', 'ManiDF_wo_Step', 'ManiDF_wo_Var', 'ManiDF_wo_Step_wo_Var']:
		use_patch_ts = False
	else:
		raise ValueError(f"Unknown model name: {args.model}. Available: ManiDF, ManiDF_wo_Step, ManiDF_wo_Var, ManiDF_wo_Step_wo_Var")

	data_obj = parse_datasets(args, patch_ts=use_patch_ts)
	input_dim = data_obj["input_dim"]

	### Model setting ###
	args.ndim = input_dim
	if args.model == 'ManiDF':
		model = ManiDF(args).to(args.device)
	elif args.model == 'ManiDF_wo_Step':
		model = ManiDF_wo_Step(args).to(args.device)
	elif args.model == 'ManiDF_wo_Var':
		model = ManiDF_wo_Var(args).to(args.device)
	elif args.model == 'ManiDF_wo_Step_wo_Var':
		model = ManiDF_wo_Step_wo_Var(args).to(args.device)
	else:
		raise ValueError(f"Unknown model name: {args.model}")

	### Model parameters ###
	total_params = sum(p.numel() for p in model.parameters())
	trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
	print(f"Model parameters: {total_params:,} ({total_params/1e6:.4f}M), Trainable: {trainable_params:,}")

	### GPU memory stats ###
	if torch.cuda.is_available():
		torch.cuda.reset_peak_memory_stats()
		print(f"Initial GPU memory: {torch.cuda.memory_allocated()/1024/1024:.2f} MB")

	##################################################################

	if(args.n < 12000):
		args.state = "debug"
		log_path = "logs/{}_{}_{}.log".format(args.dataset, args.model, args.state)
	else:
		log_path = "logs/{}_{}_{}_{}patch_{}stride_{}layer_{}lr.log". \
			format(args.dataset, args.model, args.state, args.patch_size, args.stride, args.nlayer, args.lr)

	if not os.path.exists("logs/"):
		utils.makedirs("logs/")
	logger = utils.get_logger(logpath=log_path, filepath=os.path.abspath(__file__), mode=args.logmode)
	logger.info(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
	logger.info(input_command)
	logger.info(args)

	optimizer = optim.Adam(model.parameters(), lr=args.lr)

	num_batches = data_obj["n_train_batches"]
	print("n_train_batches:", num_batches)

	best_val_mse = np.inf
	test_res = None
	best_model_state = None
	for itr in range(args.epoch):
		st = time.time()

		### Training ###
		model.train()
		for _ in range(num_batches):
			optimizer.zero_grad()
			batch_dict = utils.get_next_batch(data_obj["train_dataloader"])
			train_res = compute_all_losses(model, batch_dict)
			train_res["loss"].backward()
			optimizer.step()

		### GPU memory stats after first epoch ###
		if itr == 0 and torch.cuda.is_available():
			peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024
			current_memory = torch.cuda.memory_allocated() / 1024 / 1024
			print(f"="*50)
			print(f"[GPU Memory - After Epoch 1]")
			print(f"  Current: {current_memory:.2f} MB")
			print(f"  Peak: {peak_memory:.2f} MB")
			print(f"="*50)
			logger.info(f"GPU Memory - Current: {current_memory:.2f}MB, Peak: {peak_memory:.2f}MB")

		### Validation ###
		model.eval()
		with torch.no_grad():
			val_res = evaluation(model, data_obj["val_dataloader"], data_obj["n_val_batches"])

			### Testing ###
			if(val_res["mse"] < best_val_mse):
				best_val_mse = val_res["mse"]
				best_iter = itr
				test_res = evaluation(model, data_obj["test_dataloader"], data_obj["n_test_batches"])
				best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

			logger.info('- Epoch {:03d}, ExpID {}'.format(itr, experimentID))
			logger.info("Train - Loss (one batch): {:.5f}".format(train_res["loss"].item()))
			logger.info("Val - Loss, MSE, RMSE, MAE, MAPE: {:.5f}, {:.5f}, {:.5f}, {:.5f}, {:.2f}%" \
				.format(val_res["loss"], val_res["mse"], val_res["rmse"], val_res["mae"], val_res["mape"]*100))
			if(test_res != None):
				logger.info("Test - Best epoch, Loss, MSE, RMSE, MAE, MAPE: {}, {:.5f}, {:.5f}, {:.5f}, {:.5f}, {:.2f}%" \
					.format(best_iter, test_res["loss"], test_res["mse"],\
			 		 test_res["rmse"], test_res["mae"], test_res["mape"]*100))
			logger.info("Time spent: {:.2f}s".format(time.time()-st))

		if(itr - best_iter >= args.patience):
			print("Exp has been early stopped!")
			if best_model_state is not None:
				model.load_state_dict({k: v.to(args.device) for k, v in best_model_state.items()})
				logger.info(f"Loaded best model from epoch {best_iter}")
			if not os.path.exists("predictions/"):
				utils.makedirs("predictions/")
			pred_save_path = "predictions/{}_{}_{}_{}patch_{}stride_{}layer_{}lr_predictions.npz". \
				format(args.dataset, args.model, args.state, args.patch_size, args.stride, args.nlayer, args.lr)
			logger.info(f"Saving predictions to {pred_save_path}")
			test_res_final = evaluation_and_save_predictions(model, data_obj["test_dataloader"],
				data_obj["n_test_batches"], pred_save_path)
			logger.info("Final Test - Loss, MSE, RMSE, MAE, MAPE: {:.5f}, {:.5f}, {:.5f}, {:.5f}, {:.2f}%" \
				.format(test_res_final["loss"], test_res_final["mse"], test_res_final["rmse"],
				test_res_final["mae"], test_res_final["mape"]*100))
			sys.exit(0)

	# If training completes without early stopping
	print("Training completed!")
	if best_model_state is not None:
		model.load_state_dict({k: v.to(args.device) for k, v in best_model_state.items()})
		logger.info(f"Loaded best model from epoch {best_iter}")
	if not os.path.exists("predictions/"):
		utils.makedirs("predictions/")
	pred_save_path = "predictions/{}_{}_{}_{}patch_{}stride_{}layer_{}lr_predictions.npz". \
		format(args.dataset, args.model, args.state, args.patch_size, args.stride, args.nlayer, args.lr)
	logger.info(f"Saving predictions to {pred_save_path}")
	test_res_final = evaluation_and_save_predictions(model, data_obj["test_dataloader"],
		data_obj["n_test_batches"], pred_save_path)
	logger.info("Final Test - Loss, MSE, RMSE, MAE, MAPE: {:.5f}, {:.5f}, {:.5f}, {:.5f}, {:.2f}%" \
		.format(test_res_final["loss"], test_res_final["mse"], test_res_final["rmse"],
		test_res_final["mae"], test_res_final["mape"]*100))
