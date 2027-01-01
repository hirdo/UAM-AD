from torch.utils.data import DataLoader
from common.data_loads import load_sessions, Process
from common.utils import *
import torch
import numpy as np
import logging
from tqdm import tqdm
from models.basev3 import BaseModel
from models.rca import compute_hit_rate_at_k
from common.data_processing_utils import *

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")

import argparse
parser = argparse.ArgumentParser()
### Model params
parser.add_argument("--supervised", action="store_true")
parser.add_argument("--gpu", default=True, type=lambda x: x.lower() == "true")
parser.add_argument("--epoches", default=[50, 50], type=int, nargs='+')
parser.add_argument("--batch_size", default=128, type=int) # 可调
parser.add_argument("--confidence", default=0.92, type=float)
parser.add_argument("--alpha", default=0.5, type=float)
parser.add_argument("--learning_rate", default=0.001, type=float) # 可调 done
parser.add_argument("--patience", default=5, type=int) # 10 for zte
parser.add_argument("--random_seed", default=42, type=int) # 可调
parser.add_argument("--optim", default=-1, type=float)
parser.add_argument("--weight_decay", default=0, type=float)
parser.add_argument("--kpi_ratio", default=40, type=int)
parser.add_argument("--k", default=1, type=int)
parser.add_argument("--kpi_with_high_std", default=False, type=str2bool)
# parser.add_argument("--open_attention_discrepancy", default=False, type=str2bool)
parser.add_argument("--gpu_device", default="0", type=str)
parser.add_argument("--open_kpi_select", default=False, type=str2bool)
parser.add_argument("--open_min_max", default=False, type=str2bool)
parser.add_argument("--open_position_embedding", default=False, type=str2bool)
parser.add_argument("--sigma_matrix", default=False, type=str2bool)
parser.add_argument("--feature_type", default="template_appear", type=str, choices=["word2vec", "sequential","template_count","template_appear"])
parser.add_argument("--data", type=str, required=True)
parser.add_argument("--dataset", type=str, required=True,
                    choices=["rcaeval_re2_ob", "rcaeval_re3_ob", "rcaeval_re2_tt", "rcaeval_re3_tt",
                             "sn", "deeptralog"])
parser.add_argument("--open_kpi_normalization", default=True, type=str2bool)
parser.add_argument("--open_log_normalization", default=False, type=str2bool)
# parser.add_argument("--open_narrowing_modal_gap", default=False, type=str2bool) 
parser.add_argument("--open_narrowing_modal_gap", default=True, type=str2bool) # True for hades
parser.add_argument("--open_feature2", default=False, type=str2bool)
# parser.add_argument("--open_expand_anomaly_gap", default=False, type=str2bool) 
parser.add_argument("--open_expand_anomaly_gap", default=True, type=str2bool) # True for hades
parser.add_argument("--evaluation_sep", default=False, type=str2bool)
parser.add_argument("--open_gan_sep", default=False, type=str2bool)
parser.add_argument("--open_gan", default=True, type=str2bool)
parser.add_argument("--open_unmatch_zoomout", default=True, type=str2bool)
# parser.add_argument("--unmatch_k", default=16, type=int)
parser.add_argument("--unmatch_k", default=16, type=int)
parser.add_argument("--run_times", default=0, type=int)
parser.add_argument("--run_start", default=0, type=int, help="First run index (inclusive)")
parser.add_argument("--run_end",   default=5, type=int, help="Last run index (exclusive)")
parser.add_argument("--theta", default=0.15, type=float) # 0.3 0.15
parser.add_argument("--anomaly_rate", default=20, type=int,
                    help="Threshold sweep range (percent of top scores) of the 'oracle' F1 that is "
                         "reported next to the primary metrics.")
parser.add_argument("--val_percentile", default=95.0, type=float,
                    help="Threshold = this percentile of the normal (val) scores of the selected model; "
                         "the primary F1/precision/recall are computed at this threshold.")
parser.add_argument("--criterion", default="l1", type=str, choices=["l1", "mse"])


##### Manual params
parser.add_argument("--window_size", default=5, type=int)
parser.add_argument("--hidden_size", default=32, type=int, help="Dim of the commnon feature space") # 可调
# Fuse params
parser.add_argument("--data_type", default="kpi", choices=["fuse", "log", "kpi"])

### Trace params (Structure Autoencoder from TraceDAE)
parser.add_argument("--open_trace", default=False, type=str2bool,
                    help="Enable trace branch (GAT Structure Autoencoder). "
                         "Requires trace_node_features and trace_adj in the data.")
parser.add_argument("--num_services", default=0, type=int,
                    help="Number of service nodes in the Service Trace Graph (STG). "
                         "Leave at 0 to auto-fill from meta.pkl.")
parser.add_argument("--trace_c", default=0, type=int,
                    help="Feature dimension per node in the STG (e.g. response_time, cpu, mem, ...). "
                         "Leave at 0 to auto-fill from meta.pkl.")
parser.add_argument("--trace_dropout", default=0.1, type=float,
                    help="Dropout rate inside GAT layers")
### Async trace params (Step 4 — additive second branch, see async_trace_model_v3.py)
parser.add_argument("--open_async_trace", default=False, type=str2bool,
                    help="Enable the async trace branch (separate model, own weights, "
                         "only additive to the score). Requires async_trace_node_features "
                         "and async_msg_count_adj in the data. Independent of --open_trace: "
                         "either, both, or neither may be on.")
parser.add_argument("--async_c", default=0, type=int,
                    help="Feature dimension per node in the async branch's input "
                         "(async_out_count, async_in_count, avg_lag). Leave at 0 to "
                         "auto-fill from meta.pkl.")
parser.add_argument("--score_rule", default="raw_sum", choices=["raw_sum", "norm_sum"],
                    help="raw_sum (default, original behaviour): anomaly score = fusion_loss, threshold = "
                         "val percentile of it. norm_sum: one fused score, but log_kpi_loss / trace_dis / "
                         "trace_dis_async_count (those present) are each standardised with normal-only val "
                         "statistics, z=max(0,(T-median)/(p95-median)), before being summed; threshold = "
                         "val percentile of the sum. Replaces the primary f1/pc/rc/auroc/auprc "
                         "(raw numbers kept as raw_sum_*). Use it for BOTH the sync-only and the "
                         "sync+async run of a comparison.")
parser.add_argument("--async_order", default=None, type=str2bool,
                    help="Use the async graph's second relation (service-level precedence order, key "
                         "async_temporal_order_adj, see preprocess_deeptralog.py). Default (None): on when "
                         "meta.pkl says async_order.")
parser.add_argument("--async_gate_init_bias", default=0.0, type=float,
                    help="Initial bias of the async gate's sigmoid (0.0 -> g_async = 0.5). The async gate "
                         "only weights the async autoencoder's training loss.")
parser.add_argument("--trace_fusion", default="gated", choices=["gated", "concat"],
                    help="gated (default): residual-gated decoder. concat: one decoder over the "
                         "concatenation, no gate (CHANGE 11 in fuse_v3.py).")
parser.add_argument("--gate_lambda", default=0.01, type=float,
                    help="L1 regularizer on residual-gated trace gate g (auto-applied when open_trace=True).")
parser.add_argument("--gate_delta_lr_mult", default=1.0, type=float,
                    help="Learning rate multiplier applied only to trace_gate/delta_head params "
                         "(their gradients are structurally scaled down by the residual-gated "
                         "fusion's double zero-init, see CHANGE 8 in fuse_v3.py). 1.0 = no-op (default).")
parser.add_argument("--activity_penalty_weight", default=0.0, type=float,
                    help="Weight on a reconstruction-independent 'activity deficit' term added "
                         "to the anomaly score: how far below the normal training activity level "
                         "(kpi_features.sum + log_features.sum) a window's raw input is. Catches "
                         "'went silent' faults whose near-empty input reconstructs too well to "
                         "score as anomalous on reconstruction loss alone. 0.0 = no-op (default).")
parser.add_argument("--fuse_type", default="multi_modal_self_attn", choices=["concat", "cross_attn", "sep_attn","multi_modal_self_attn"])
parser.add_argument("--attn_type", default="add", choices=["dot", "add","qkv"])
parser.add_argument("--enable_rca", default=False, type=str2bool,
                    help="Root Cause Localization (TraceDAE §E): rank service nodes by "
                         "per-node reconstruction score for every window flagged anomalous. "
                         "Requires open_trace=True.")
parser.add_argument("--rca_top_k", default=3, type=int,
                    help="Number of top-ranked candidate services to report per anomalous window.")

### Kpi params
parser.add_argument("--inner_dropout", default=0.5, type=float)

### Log params
parser.add_argument("--log_layer_num", default=4, type=int)
parser.add_argument("--log_dropout", default=0.1, type=float)
parser.add_argument("--transformer_hidden", default=1024, type=int)

# Word params
parser.add_argument("--word2vec_model_type", default="fasttext", type=str, choices=["naive","fasttext","skip-gram"])
parser.add_argument("--word_embedding_dim", default=32, type=int)
parser.add_argument("--word_window", default=5, type=int)
parser.add_argument("--word2vec_epoch", default=50, type=int)

### Control params
parser.add_argument("--pre_model", default=None, type=str)
parser.add_argument("--dump_components", default=None, type=str,
                    help="With --pre_model: skip evaluation and save per-window score components "
                         "(log_kpi_loss / trace_dis / trace_dis_async_count / fusion / labels, for val and "
                         "test) to this .npz, so score-combination rules can be compared offline.")
parser.add_argument("--word2vec_save_dir", default="../trained_wv/", type=str)
parser.add_argument("--result_dir", default="../result21/", type=str)
parser.add_argument("--test_pkl",   default=None, type=str,
                    help="Override test.pkl path for per-scenario evaluation. "
                         "If None, uses {data}/test.pkl as usual.")
parser.add_argument("--main_model", default="hades", choices=["hades", "join-hades", "concat-hades", "sep-hades", "agn-hades", "one-hades", "met-hades", "anno-hades"])

params = vars(parser.parse_args())

# Auto-load metadata saved by the preprocess_* scripts (num_services, trace_c, etc.)
import pickle as _pkl
_meta_path = os.path.join(params["data"], "meta.pkl")
if os.path.exists(_meta_path):
    with open(_meta_path, "rb") as _f:
        _meta = _pkl.load(_f)
    # Only override if the user did not explicitly set them (still at default 0)
    if params.get("num_services", 0) == 0 and "num_services" in _meta:
        params["num_services"] = _meta["num_services"]
    if params.get("trace_c", 0) == 0 and "trace_c" in _meta:
        params["trace_c"] = _meta["trace_c"]
    if params.get("async_c", 0) == 0 and "async_c" in _meta:
        params["async_c"] = _meta["async_c"]
    params["service2idx"] = _meta.get("service2idx", {})
    if params.get("async_order") is None:
        params["async_order"] = bool(_meta.get("async_order", False))
    _async_mask = _meta.get("async_edge_mask")
    # list, not ndarray: dump_params() JSON-dumps the whole params dict for
    # params.json, and json can't serialize an ndarray. torch.as_tensor()
    # (async_trace_model_v3.py) accepts a nested list just as well.
    params["async_edge_mask"] = _async_mask.tolist() if _async_mask is not None else None
    logging.info(f"Loaded meta.pkl: num_services={params['num_services']}, "
                 f"trace_c={params['trace_c']}")

seed_everything(params["random_seed"])
os.environ ["CUDA_VISIBLE_DEVICES"] = params["gpu_device"]

if params["gpu"] and torch.cuda.is_available():
    device = torch.device("cuda")
    logging.info("Using GPU...")
else:
    device = torch.device("cpu")
    logging.info("Using CPU...")

def main(var_nums):
    logging.info("^^^^^^^^^^ Current Model:"+params["main_model"]+", "+str(params["hash_id"])+" ^^^^^^^^^^")

    ###### Load data  ######
    train_chunks, unlabel_chunks, val_chunks, test_chunks = load_sessions(data_dir=params["data"], **params)

    unsupervised_chunks = {}
    for key, value in train_chunks.items():
        if value["label"] == 0:
            unsupervised_chunks[key] = value
    for key, value in unlabel_chunks.items():
        if value["label"] == 0:
            unsupervised_chunks[key] = value

    if params["supervised"]:
        train_chunks.update(unlabel_chunks)
    processed = Process(var_nums, train_chunks, unlabel_chunks, unsupervised_chunks,
                        test_chunks, val_chunks=val_chunks or None, **params)

    if params["open_async_trace"] and not processed.async_usable:
        # the flag only requests the branch; the data show no async signs (Process logged why), so it is not built.
        params["open_async_trace"] = False
        json_pretty_dump(params, os.path.join(params["result_dir"], params["hash_id"], "params.json"))   # params.json keeps the EFFECTIVE setting

    for key, value in processed.test_chunks.items():
        params["kpi_c"] = len(value["kpis"])
        params["log_c"] = len(value["log_features"])
        break

    print(params)
    bz = params["batch_size"]
    unlabel_loader = DataLoader(processed.dataset["unlabel"], batch_size=bz, shuffle=True,  pin_memory=True)
    test_loader    = DataLoader(processed.dataset["test"],    batch_size=bz, shuffle=False, pin_memory=True)
    val_loader     = DataLoader(processed.dataset["val"],     batch_size=bz, shuffle=False, pin_memory=True) \
                     if processed.dataset.get("val") else None

    ##### Build/Train model #####
    if params['data_type'] != 'kpi':
        vocab_size = processed.ext.meta_data["vocab_size"]
        logging.info("Known word number: {}".format(vocab_size))
    else:
        vocab_size = 300
    model = BaseModel(device=device, var_nums=var_nums, vocab_size=vocab_size, **params)

    if params["pre_model"] is None:  # train
        if params["supervised"]:
            pass
        else:
            scores = model.unsupervised_fit(unlabel_loader, test_loader, val_loader=val_loader)
    else:
        model.load_model(params["pre_model"])
        if params.get("dump_components"):
            comps = {}
            for split, loader in (("val", val_loader), ("test", test_loader)):
                for k, v in model._score_components(loader).items():
                    comps[f"{split}_{k}"] = v
            np.savez(params["dump_components"], **comps)
            logging.info(f"Dumped score components -> {params['dump_components']}")
            return
        scores, test_embeds = model.evaluate(test_loader)
        if params.get("enable_rca") and model.open_trace:
            rca_records = model.localize_root_causes(
                test_loader, threshold=scores.get("threshold"),
                top_k=params.get("rca_top_k", 3))
            scores["rca_records"] = rca_records
            scores["rca_metrics"] = compute_hit_rate_at_k(rca_records)

    ##### Record results #####
    dump_scores(params["result_dir"], params["hash_id"], scores, model.train_time)
    if scores.get("rca_records"):
        dump_rca_results(params["result_dir"], params["hash_id"],
                          scores["rca_records"], scores.get("rca_metrics"))
    logging.info("Current hash id {}".format(params["hash_id"]))

for run_times in range(params["run_start"], params["run_end"]):
    params["run_times"] = run_times
    seed_everything(params["random_seed"] + run_times)   # different seed per run
    if params["dataset"] == "rcaeval_re3_ob":
        params["open_kpi_select"] = False
    elif params["dataset"] == "rcaeval_re2_ob":
        params["open_kpi_select"] = False
        params.setdefault("window_size", 60)
        params.setdefault("open_kpi_normalization", True)
        params.setdefault("feature_type", "template_appear")
        params.setdefault("kpi_ratio", 40)
    else:
        params["open_kpi_select"] = False
    params["hash_id"] = dump_params(params)
    main([4,3,2,2])
