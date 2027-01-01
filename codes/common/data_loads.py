import os
import pickle
import logging
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from common.semantics import FeatureExtractor
import logging
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import MinMaxScaler, RobustScaler

def load_sessions(data_dir, **keywds):  # both log and kpi
    logging.info("Load from {}".format(data_dir))
    with open(os.path.join(data_dir, "train.pkl"), "rb") as fr:
        train = pickle.load(fr)
    with open(os.path.join(data_dir, "unlabel.pkl"), "rb") as fr:
        unlabel = pickle.load(fr)
    # Allow --test_pkl override for per-scenario evaluation
    test_pkl_path = keywds.get("test_pkl") or os.path.join(data_dir, "test.pkl")
    with open(test_pkl_path, "rb") as fr:
        test = pickle.load(fr)
    # Load val.pkl if present (unseen normal windows for threshold estimation)
    val_pkl_path = os.path.join(data_dir, "val.pkl")
    val = pickle.load(open(val_pkl_path, "rb")) if os.path.exists(val_pkl_path) else {}
    if keywds["dataset"] == "sn" or keywds["dataset"].startswith("rcaeval_"):
        normalize_trace(train, unlabel, val, test, keywds["dataset"])
    return train, unlabel, val, test

TRACE_CLIP = 10.0

def normalize_trace(train, unlabel, val, test, dataset):
    """The one recipe of the trace node features for every dataset. Reference = the normal training samples (RCAEval: those of the same run).
      call_count, avg_dur, max_dur: divided by the largest reference value (over all services);
      latency_dev: z-score of avg_dur against the mean and std of the same service in the reference;
      then every feature is clipped to [-TRACE_CLIP, TRACE_CLIP]. error_rate and root_rate are already shares in [0, 1].
    The pkls keep their own units (the competitors read them too). Those units cancel in the division: seconds (SN), share of the run
    maximum (RCAEval). Only SN's call_count, stored as log1p(n) / 10, has to be turned back into n first."""
    is_sn = dataset == "sn"
    run_of = (lambda k: "") if is_sn else (lambda k: k.rsplit("_", 1)[0])   # RCAEval id = <service>_<fault>_<run>_<second>

    def raw(sample):
        x = np.array(sample["trace_node_features"], dtype=np.float64)
        if is_sn:
            x[:, 0] = np.expm1(10 * x[:, 0])
        return x

    reference = {}
    for k, s in {**train, **unlabel}.items():
        if s["label"] == 0:
            reference.setdefault(run_of(k), []).append(raw(s))
    stats = {}
    for run, xs in reference.items():
        x = np.stack(xs)                                    # [samples, services, 6]
        top = x[:, :, :3].max(axis=(0, 1))
        top[top == 0] = 1.0                                 # a run without trace data
        avg = x[:, :, 1] / top[1]
        stats[run] = top, avg.mean(axis=0), avg.std(axis=0) + 1e-6
    for split in (train, unlabel, val, test):
        for k, s in split.items():
            top, mean, std = stats[run_of(k)]
            x = raw(s)
            x[:, :3] /= top
            x[:, 5] = (x[:, 1] - mean) / std
            s["trace_node_features"] = np.clip(x, -TRACE_CLIP, TRACE_CLIP).astype(np.float32)

def call_graph(adj):
    """The one graph recipe of every dataset: 0/1, directed (row = caller, column = callee), diagonal 1. The RCAEval pkls
    store call shares; they are left as they are (the competitors read them too) and converted here."""
    a = np.asarray(adj) > 0
    return (a | np.eye(len(a), dtype=bool)).astype(np.float32)


class myDataset(Dataset):
    def __init__(self, sessions, window_size=100, test_flag=False):
        self.data = []
        self.window=[]
        self.idx2id = {}
        self.window_size = window_size
        self.test_flag = test_flag
        # Detect whether trace data is present in the dataset
        first_item = next(iter(sessions.values()))
        self.has_trace = "trace_node_features" in first_item and "trace_adj" in first_item
        # Async trace branch (Step 4, additive, mirrors has_trace above): a
        # second, independent set of keys a preprocessor may or may not write.
        # See async_trace_model_v3.py.
        self.has_async_trace = "async_trace_node_features" in first_item and "async_msg_count_adj" in first_item
        # Second relation of the async graph (service-level "Sequence" relation,
        # see preprocess_deeptralog._order_adj); optional on top of the async keys above.
        self.has_async_order = self.has_async_trace and "async_temporal_order_adj" in first_item
        for idx, block_id in enumerate(sessions.keys()):
            self.idx2id[idx] = block_id
            item = sessions[block_id]
            sample = {
                'idx': idx,
                'label': int(item['label']),
                'kpi_features': item['kpis'],
                'unmatched_kpi_features': item['unmatched_kpi_features'],
                'raw_logs': item["logs"],
                'log_features': item['log_features'],
            }
            if self.has_trace:
                sample['trace_node_features'] = item['trace_node_features']  # [num_services, trace_c]
                item['trace_adj'] = call_graph(item['trace_adj'])
                sample['trace_adj'] = item['trace_adj']                      # [num_services, num_services]
            if self.has_async_trace:
                sample['async_trace_node_features'] = item['async_trace_node_features']  # [num_services, async_c]
                sample['async_msg_count_adj'] = item['async_msg_count_adj']                      # [num_services, num_services]
            if self.has_async_order:
                sample['async_temporal_order_adj'] = item['async_temporal_order_adj']                      # [num_services, num_services]
            self.data.append(sample)
        
        if test_flag:
            for i in range(window_size,len(self.data),window_size):
                self.window.append(self.data[i-window_size:i])
        else:
            for i in range(len(self.data)-window_size):
                self.window.append(self.data[i:i+window_size])

        # self.window=[]
        # for idx in range(len(self.data)-window_size):
        #     self.window.append(self.data[idx:idx+window_size])


    def __len__(self):
        return len(self.window)
    def __getitem__(self, idx):
        log_template = []
        kpis = []
        labels = []
        kpis2 = []
        trace_nodes_list = []
        trace_adjs_list = []
        async_nodes_list = []
        async_adjs_list = []
        async_order_list = []

        for block in self.window[idx]:
            kpis.append(block["kpi_features"])
            log_template.append(block["log_features"])
            labels.append(block["label"])
            kpis2.append(block["unmatched_kpi_features"])
            if self.has_trace:
                trace_nodes_list.append(block["trace_node_features"])  # [num_services, trace_c]
                trace_adjs_list.append(block["trace_adj"])             # [num_services, num_services]
            if self.has_async_trace:
                async_nodes_list.append(block["async_trace_node_features"])  # [num_services, async_c]
                async_adjs_list.append(block["async_msg_count_adj"])             # [num_services, num_services]
            if self.has_async_order:
                async_order_list.append(block["async_temporal_order_adj"])            # [num_services, num_services]

        result = {
            "kpi_features": torch.FloatTensor(np.array(kpis)),
            "log_features": torch.FloatTensor(np.array(log_template)),
            "labels": torch.tensor(labels),
            "unmatched_kpi_features": torch.FloatTensor(np.array(kpis2)),
        }
        if self.has_trace:
            # trace_node_features: [window_size, num_services, trace_c]
            # trace_adj:           [window_size, num_services, num_services]
            result["trace_node_features"] = torch.FloatTensor(np.array(trace_nodes_list))
            result["trace_adj"] = torch.FloatTensor(np.array(trace_adjs_list))
        if self.has_async_trace:
            result["async_trace_node_features"] = torch.FloatTensor(np.array(async_nodes_list))
            result["async_msg_count_adj"] = torch.FloatTensor(np.array(async_adjs_list))
        if self.has_async_order:
            result["async_temporal_order_adj"] = torch.FloatTensor(np.array(async_order_list))
        return result
    def __get_session_id__(self, idx):
        return self.idx2id[idx]


# Minimum number of window steps that carry async messages for the async branch to have anything to learn from: the same minimum
# BaseModel.evaluate_norm_sum needs to normalise the async count term within the message-bearing steps.
ASYNC_MIN_MSG_ENTRIES = 40


def async_message_entries(dataset):
    """(window steps that carry >= 1 async message, window steps) of a myDataset with async keys. A step carries a message when the summed
    async out-count (col 0 of async_trace_node_features is log1p(count)) is >= 0.5 -- the same test as BaseModel._score_components."""
    n_msg = n_all = 0
    for window in dataset.window:
        for block in window:
            n_all += 1
            n_msg += int(np.expm1(block["async_trace_node_features"][:, 0]).sum() >= 0.5)
    return n_msg, n_all


def normalize_data(data, scaler=None):
    data = np.asarray(data, dtype=np.float32)
    if np.any(sum(np.isnan(data))):
        data = np.nan_to_num(data)

    if scaler is None:
        scaler = MinMaxScaler()
        scaler.fit(data)
        # scaler.data_range_
    data = scaler.transform(data)
    # print("Data normalized")

    return data, scaler

def get_features(chunks):
    kpis = []
    labels = []
    logs = []
    for k,v in chunks.items():
        kpis.append(v["kpis"])
        labels.append(v["label"])
        logs.append(v["log_features"])
    kpis = np.array(kpis)
    labels = np.array(labels)
    logs = np.array(logs)
    return {"kpis":kpis,"labels":labels,"logs":logs}

def kpi_selection(train_kpis,unlabel_kpi,test_kpi,**params):
    stds = []
    for i in range(train_kpis.shape[1]):
        stds.append(np.std(train_kpis[:,i]))
    stds = np.array(stds)
    threshold= np.percentile(stds,params["kpi_ratio"])
    pred=[1 if d < threshold  else 0 for d in stds]
    if params["kpi_with_high_std"]:
        pred=[1 if d > threshold  else 0 for d in stds]
    train_kpis_ = []
    unlabel_kpi_ = []
    test_kpi_ = []
    for i in range(len(pred)):
        if pred[i]:
            train_kpis_.append(train_kpis[:,i])
            if len(unlabel_kpi)>0:
                unlabel_kpi_.append(unlabel_kpi[:,i])
            test_kpi_.append(test_kpi[:,i])
    train_kpis = np.array(train_kpis_).T
    if len(unlabel_kpi)>0:
        unlabel_kpi = np.array(unlabel_kpi_).T
    test_kpi = np.array(test_kpi_).T
    # if not os.path.exists("../data/cliped/train.npy"):
        #     np.save("../data/cliped/train.npy",train_kpis)
        #     np.save("../data/cliped/test.npy",test_kpi)
        #     np.save("../data/cliped/test_label.npy",test_labels)
    return train_kpis,unlabel_kpi,test_kpi
    

def reconstruction_chunks(features,chunks):
    cnt = 0
    new_chunks = {}
    for k,v in chunks.items():
        v["kpis"] = features["kpis"][cnt]
        v["log_features"] = features["logs"][cnt]
        new_chunks[k] = v
        cnt += 1
    return new_chunks
    

def normalization(train_chunks, unlabel_chunks, test_chunks, val_chunks=None, **params):
    train_features   = get_features(train_chunks)
    unlabel_features = get_features(unlabel_chunks)
    test_features    = get_features(test_chunks)
    val_features     = get_features(val_chunks) if val_chunks else None

    if params["open_kpi_normalization"]:
        train_features["kpis"],   scaler = normalize_data(train_features["kpis"],   scaler=None)
        unlabel_features["kpis"], _      = normalize_data(unlabel_features["kpis"], scaler=scaler)
        test_features["kpis"],    _      = normalize_data(test_features["kpis"],    scaler=scaler)
        if val_features:
            val_features["kpis"], _      = normalize_data(val_features["kpis"],     scaler=scaler)

    if params["open_log_normalization"]:
        train_features["logs"],   scaler = normalize_data(train_features["logs"],   scaler=None)
        unlabel_features["logs"], _      = normalize_data(unlabel_features["logs"], scaler=scaler)
        test_features["logs"],    _      = normalize_data(test_features["logs"],    scaler=scaler)
        if val_features:
            val_features["logs"], _      = normalize_data(val_features["logs"],     scaler=scaler)

    if params["open_kpi_select"]:
        train_features["kpis"], unlabel_features["kpis"], test_features["kpis"] = \
            kpi_selection(train_features["kpis"], unlabel_features["kpis"], test_features["kpis"], **params)

    new_train_chunks   = reconstruction_chunks(train_features,   train_chunks)
    new_unlabel_chunks = reconstruction_chunks(unlabel_features, unlabel_chunks)
    new_test_chunks    = reconstruction_chunks(test_features,    test_chunks)
    new_val_chunks     = reconstruction_chunks(val_features, val_chunks) if val_chunks else None

    return new_train_chunks, new_unlabel_chunks, new_test_chunks, new_val_chunks

def construct_unmatched_data(data, params):
    temp_data = []
    for idx,dic in enumerate(data.items()) :
        temp_data.append(dic)
    
    for idx,dic in enumerate(temp_data) :
        old_kpis = temp_data[idx][1]["kpis"]
        old_log = temp_data[idx][1]["log_features"]
        new_id = np.random.randint(len(temp_data))
        max_tries = 500
        tries = 0
        while tries < max_tries and (
            (temp_data[new_id][1]["log_features"] == old_log).all()
            or np.abs(temp_data[new_id][1]["kpis"] - old_kpis).mean() < params["theta"]
        ):
            new_id = np.random.randint(len(temp_data))
            tries += 1
        new_kpis = temp_data[new_id][1]["kpis"]
        temp_data[idx][1]["unmatched_kpi_features"] = new_kpis
    idx = 0
    for k,v in data.items() :
        data[k]["unmatched_kpi_features"] = temp_data[idx][1]["unmatched_kpi_features"]
        idx+=1
    return data

class Process():
    def __init__(self, var_nums, labeled_train, unlabel_train, unsupervised_train, test_chunks, val_chunks=None, supervised=False, **kwargs):
        self.var_nums = var_nums
        self.kpi_kns = None
        self.log_kns = None
        self.ext = FeatureExtractor(**kwargs)
        self.__train_ext(labeled_train, unlabel_train)

        del labeled_train

        if not supervised:
            unlabel_train = self.ext.transform(unsupervised_train, datatype="unlabel train")

        test_chunks = self.ext.transform(test_chunks, datatype="test")
        if val_chunks:
            val_chunks = self.ext.transform(val_chunks, datatype="val")

        labeled_train, unlabel_train, test_chunks, val_chunks = normalization(
            unlabel_train, unlabel_train, test_chunks, val_chunks, **kwargs
        )

        logging.info('Data loaded done!')

        self.unlabel_train = construct_unmatched_data(unlabel_train, kwargs)
        self.test_chunks   = construct_unmatched_data(test_chunks,   kwargs)
        if val_chunks:
            val_chunks = construct_unmatched_data(val_chunks, kwargs)

        ws = kwargs["window_size"]
        self.dataset = {
            'unlabel': myDataset(self.unlabel_train, window_size=ws) if not supervised else None,
            'test':    myDataset(self.test_chunks,   window_size=ws, test_flag=True),
            'val':     myDataset(val_chunks, window_size=ws) if val_chunks else None,
        }

        # --open_async_trace is a REQUEST: the branch is built only if the data show async signs (run.py reads
        # self.async_usable). Signs = the async keys exist AND the normal training windows carry enough async messages
        # (ASYNC_MIN_MSG_ENTRIES). No labels are used, so this says "there is async interaction to learn from", not
        # "async faults are detectable".
        probe = self.dataset['unlabel'] or self.dataset['test']
        has_async, has_order = probe.has_async_trace, probe.has_async_order
        self.async_msg_entries = async_message_entries(probe) if has_async else None
        self.async_usable = has_async and self.async_msg_entries[0] >= ASYNC_MIN_MSG_ENTRIES
        if kwargs.get("open_async_trace"):
            if self.async_usable:
                n_msg, n_all = self.async_msg_entries
                logging.info(f"Async trace branch: ACTIVE -- dataset has async_trace_node_features/async_msg_count_adj "
                              f"(order relation {'present' if has_order else 'ABSENT'}); {n_msg} of {n_all} training window steps "
                              f"({n_msg / max(n_all, 1):.1%}) carry async messages (minimum {ASYNC_MIN_MSG_ENTRIES}).")
            elif has_async:
                logging.warning(f"Async trace branch: --open_async_trace True but only {self.async_msg_entries[0]} of "
                                 f"{self.async_msg_entries[1]} training window steps carry async messages (minimum "
                                 f"{ASYNC_MIN_MSG_ENTRIES}) -- the branch will be switched OFF.")
            else:
                logging.warning("Async trace branch: --open_async_trace True but this dataset has NO "
                                 "async_trace_node_features/async_msg_count_adj -- the branch will be switched OFF "
                                 "(this run is equivalent to --open_async_trace False).")
        elif has_async:
            logging.info("Async trace branch: this dataset HAS async_trace_node_features/async_msg_count_adj "
                          "but --open_async_trace is False this run -- branch not built.")
        
    def __train_ext(self, a, b):
        a.update(b)
        self.ext.fit(a)
    
    def __transform_kpi(self, chunks):
        for id, dict in chunks.items():
            kpis = dict['kpis']

            if kpis.shape[0] != sum(self.var_nums): kpis = kpis.T
            chunks[id]['kpi_features'] = []
            pre_num = 0
            for num in self.var_nums:
                chunks[id]['kpi_features'].append(kpis[pre_num:pre_num+num, :])
                pre_num += num
            # kpis = kpis.mean(1) #这一句是专门求10s平均，为了跟日志数据对齐
            # logs = dict["log_features"]
            # chunk_kpi = np.concatenate((kpis, logs))
            # chunks[id]["features"]=chunk_kpi
        return chunks

    def __transform_cluster(self,chunks):
        total_kpi=[]
        total_log=[]
        for id,dict in tqdm(chunks.items()):
            total_kpi.append(chunks[id]["kpis"])
            total_log.append(chunks[id]["log_features"])
        size = len(chunks)
        #分别做聚类，得到每个窗口的聚类标签，方便后面做模态间和模态内的无监督学习
        if not self.kpi_kns and not self.log_kns:
            self.kpi_kns = AgglomerativeClustering(linkage="ward", n_clusters=10)
            self.log_kns = AgglomerativeClustering(linkage="ward", n_clusters=10)
            predict_kpi = self.kpi_kns.fit_predict(np.array(total_kpi).reshape(size, -1))
            predict_log = self.log_kns.fit_predict(np.array(total_log).reshape(size, -1))

        else:
            predict_kpi = self.kpi_kns.predict(np.array(total_kpi).reshape(size, -1))
            predict_log = self.log_kns.predict(np.array(total_log).reshape(size, -1))

            chunks[id]["cluster_kpi"]=predict_kpi[id]
            chunks[id]["cluster_log"]=predict_log[id]
        return chunks

    def __transform_graph(self,chunks):
        pass
        #
        #
        # # columns_name=["user_cpu","system_cpu","io_wait","idle","rkB_s","wkB_s","util","memused","commit","rxkB_s","txkB_s"]+[ "log_{}".format(k) for k in range(self.ext.cluster_y_pred.max()+1)]
        # columns_name=["user_cpu","system_cpu","io_wait","idle","rkB_s","wkB_s","util","memused","commit","rxkB_s","txkB_s"]+[ k for k in self.ext.log2id_train.keys()]
        # columns_name.remove("padding")
        #
        # df=pd.DataFrame(data=total_kpi,columns=columns_name)
        #
        # unseen_tem=df.loc[:, (df == 0).all()].columns
        # df.drop(columns=unseen_tem,inplace=True)
        # df.reset_index(inplace=True)
        # labels = df.columns.to_list()
        # p = pc(
        #     suff_stat={"C": df.corr().values, "n": df.shape[0]},
        #     verbose=True
        # )
        #
        # # DFS 因果关系链
        # for num in range(len(labels)):
        #     print(get_causal_chains(p, start=num, labels=labels))
        #
        # # 画图
        # plot(p, labels, "./causal_graph",)
        # with open("./graph_adj","wb") as f:
        #     pickle.dump(p,f)
        # df.to_csv("df.csv",index=False)
        # print("save pc and figure")
        # return chunks,p
