"""Recurrent decoder: a causal GRU from smoothed spike counts to 2D velocity.

Same interface as the linear decoders: features X[T, N] (the same causally smoothed
spikes), velocity y[T, 2], boolean masks over bins. Prediction runs the GRU forward over
the whole session, one bin at a time, carrying the hidden state, so it is causal and an
online version is exactly one GRU step per bin.

Training uses random 2 s chunks (100 bins) cut from the training part of the session. Each
chunk starts from a zero hidden state; the first `burn_in` bins only warm the state up and
are left out of the loss. Loss is MSE on z-scored velocity, counted only on training bins.
The epoch with the best validation R² is kept (early stopping).

`unit_dropout` (default 0; the channel-loss experiments use 0.5): channel-dropout training. For each
training chunk a loss rate r is drawn uniformly from [0, unit_dropout], and each unit is
silenced with probability r for the whole chunk. A silenced unit reads exactly what a dead
channel reads (zero spikes, i.e. -mean/sd after z-scoring), with no 1/(1-r) rescaling, so
training sees what a dead channel looks like at test. Drawing r per chunk exposes the
model to a range of loss levels instead of a single one. Early stopping still uses clean
validation data.

Torch is imported here and not in decoders/__init__.py, so the linear code still runs
without it.
"""
import copy
import time

import numpy as np
import torch
from torch import nn


MIN_LOSS_BINS = 10   # a training chunk needs at least this many loss bins after burn-in


def chunk_starts(train, chunk, burn_in, excluded=None):
    """
    Bins where a training chunk may start.
    train [T]: boolean mask, True on training bins (time-ordered blocks plus gaps).
    chunk: chunk length in bins; burn_in: leading bins that only warm up the state.
    excluded [T] or None: bins no chunk may contain (validation, test and purged bins).
        Needed when training lies on both sides of a held-out block (blocked CV): a chunk
        crossing that block would feed its spikes into the state behind training bins,
        even though those bins carry no loss. None: only the end cap below applies, which
        is enough when training comes first (the Experiment A split).
    Returns an int array of start bins. Every chunk ends at or before the last training
    bin, contains no excluded bin, and its loss window (bins burn_in..chunk-1) holds at
    least MIN_LOSS_BINS training bins.
    """
    last_train_bin = np.flatnonzero(train)[-1]

    # Candidate starts: the chunk [start, start + chunk) must end at last_train_bin or before.
    starts = np.arange(0, last_train_bin - chunk + 2)

    # Drop chunks containing an excluded bin (running sum over the excluded mask).
    if excluded is not None:
        running_excluded = np.concatenate([[0], np.cumsum(excluded)])
        starts = starts[running_excluded[starts + chunk] - running_excluded[starts] == 0]

    # Count training bins in each chunk's loss window with a running sum over the mask.
    running_count = np.concatenate([[0], np.cumsum(train)])
    n_loss_bins = running_count[starts + chunk] - running_count[starts + burn_in]
    return starts[n_loss_bins >= MIN_LOSS_BINS]


def chunk_loss(prediction, target, weight):
    """
    Training loss: squared error summed over the 2 velocity axes, averaged over the bins
    that count (weight 1: training bins after burn-in; weight 0: burn-in and gap bins).
    prediction [B, T, 2], target [B, T, 2]: z-scored velocity; weight [B, T].
    Returns a scalar tensor. An untrained model predicting about 0 scores about 2, since
    z-scored targets have variance 1 per axis.
    """
    squared_error = ((prediction - target) ** 2).sum(-1)          # [B, T]
    return (squared_error * weight).sum() / weight.sum().clamp(min=1)


def silence_units(batch, dead_value, max_rate):
    """
    Channel dropout for one training batch: simulates dead recording channels.
    batch [B, T, N]: B chunks of T bins, N units, already z-scored.
    dead_value [N]: what each unit reads when its channel is dead, i.e. zero raw spikes,
        which is -mean/sd after z-scoring (not 0, which would be mean-imputation).
    max_rate: float, the upper end of the per-chunk loss rate.
    Returns (silenced [B, T, N], dead [B, 1, N]); dead is True for a silenced unit.
    """
    n_chunks = batch.shape[0]
    n_units = batch.shape[2]

    # Each chunk gets its own loss rate r ~ U(0, max_rate), so training covers a range of
    # loss levels rather than one fixed level.
    rate = torch.rand(n_chunks, 1, 1) * max_rate

    # Each unit dies with probability r for the whole chunk (the time axis has size 1 and
    # broadcasts), like a channel that fails and stays failed.
    dead = torch.rand(n_chunks, 1, n_units) < rate

    # Dead units read their dead value; live units pass through unchanged. There is no
    # 1/(1-r) rescaling of the survivors, because a real array doesn't rescale either.
    silenced = torch.where(dead, dead_value, batch)
    return silenced, dead


class _Net(nn.Module):
    def __init__(self, n_in, hidden, n_layers, dropout):
        super().__init__()
        gru_dropout = 0.0                     # torch applies GRU dropout only between layers
        if n_layers > 1:
            gru_dropout = dropout
        self.gru = nn.GRU(n_in, hidden, n_layers, batch_first=True, dropout=gru_dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 2)

    def forward(self, x, h=None):
        """
        x [B, L, N]: B sequences of L bins, N z-scored units; h: initial hidden state
        [n_layers, B, hidden] or None (zeros). Returns (velocity [B, L, 2] in z-scored
        units, final hidden state), one output per input bin, causal by construction.
        """
        z, h = self.gru(x, h)
        return self.out(self.drop(z)), h


class GRUDecoder:
    name = "GRU"

    def __init__(self, hidden=128, n_layers=1, dropout=0.2, lr=2e-3, weight_decay=1e-4,
                 chunk=100, burn_in=10, batch=32, max_epochs=60, patience=8,
                 unit_dropout=0.0, seed=0, verbose=False):
        self.hidden, self.n_layers, self.dropout = hidden, n_layers, dropout
        self.lr, self.weight_decay = lr, weight_decay
        self.chunk, self.burn_in, self.batch = chunk, burn_in, batch
        self.max_epochs, self.patience = max_epochs, patience
        self.unit_dropout, self.seed, self.verbose = unit_dropout, seed, verbose

    def params(self):
        return {"hidden": self.hidden, "n_layers": self.n_layers, "dropout": self.dropout,
                "lr": self.lr, "weight_decay": self.weight_decay,
                "unit_dropout": self.unit_dropout}

    def _build_net(self, n_in):
        return _Net(n_in, self.hidden, self.n_layers, self.dropout)

    # ------------------------------------------------------------------ fitting
    def fit(self, X, y, train, val, excluded=None):
        """
        Train on random chunks of the training bins, with early stopping on validation R².
        X [T, N]: features (smoothed or raw spike counts) for the whole session; y [T, 2]:
        velocity; train, val [T]: boolean bin masks; excluded [T] or None: bins no training
        chunk may contain (see chunk_starts). Inputs and targets are z-scored with
        training-bin statistics. Each "epoch" draws per_epoch chunk starts, enough chunks
        for their loss windows to cover about as many bins as the training set. After each
        epoch the whole session is predicted and validation R² recorded; the best epoch's
        weights are kept, and training stops after `patience` epochs without improvement
        (or at max_epochs). Returns self.
        """
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.x_mu, self.x_sd = X[train].mean(0), X[train].std(0) + 1e-6
        self.y_mu, self.y_sd = y[train].mean(0), y[train].std(0) + 1e-6
        Xz = torch.from_numpy(((X - self.x_mu) / self.x_sd).astype(np.float32))
        yz = torch.from_numpy(((y - self.y_mu) / self.y_sd).astype(np.float32))
        w = torch.from_numpy(train.astype(np.float32))

        starts = chunk_starts(train, self.chunk, self.burn_in, excluded)
        # Chunks per epoch: training bins / loss bins per chunk, so one epoch covers about
        # as many loss bins as there are training bins (chunks are drawn at random).
        per_epoch = max(1, int(train.sum() // (self.chunk - self.burn_in)))

        N = X.shape[1]
        self.net = self._build_net(N)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        offs = torch.arange(self.chunk)
        zero_z = torch.from_numpy((-self.x_mu / self.x_sd).astype(np.float32))  # a dead unit
        best, best_state, bad, self.history = -np.inf, None, 0, []
        for epoch in range(self.max_epochs):
            self.net.train()
            replace = per_epoch > len(starts)     # with replacement only when there are too few chunks
            order = rng.choice(starts, size=per_epoch, replace=replace)
            for b in range(0, per_epoch, self.batch):
                # Bin indices of this batch's chunks: [B, chunk] = start (column) + offset (row).
                idx = torch.from_numpy(order[b:b + self.batch]).long()[:, None] + offs
                xb, yb, wb = Xz[idx], yz[idx], w[idx].clone()
                wb[:, :self.burn_in] = 0
                if self.unit_dropout > 0:
                    xb, _ = silence_units(xb, zero_z, self.unit_dropout)
                pred, _ = self.net(xb)
                loss = chunk_loss(pred, yb, wb)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()

            r2 = _r2(y[val], self.predict(X, rows=val))
            self.history.append(r2)
            if self.verbose:
                print(f"      epoch {epoch:2d}  loss {loss.item():.3f}  val R² {r2:.3f}")
            if r2 > best + 1e-4:
                best, best_state, bad = r2, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.val_r2, self.epochs_run = best, epoch + 1
        return self

    # ------------------------------------------------------------------ prediction
    @torch.no_grad()
    def predict(self, X, rows=None, block=5000):
        """Run forward over the whole session, carrying the hidden state across blocks."""
        self.net.eval()
        Xz = torch.from_numpy(((X - self.x_mu) / self.x_sd).astype(np.float32))[None]
        h, out = None, []
        for s in range(0, Xz.shape[1], block):
            p, h = self.net(Xz[:, s:s + block], h)
            out.append(p[0])
        pred = torch.cat(out).numpy() * self.y_sd + self.y_mu
        pred = pred.astype(np.float32)
        if rows is None:
            return pred
        return pred[rows]

    @torch.no_grad()
    def step_latency_us(self, X, n=2000):
        """Mean time for one online step (z-score, one GRU cell update per layer, readout),
        single-threaded CPU, batch of one."""
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cells = []
        for k in range(self.n_layers):
            n_in = self.hidden                    # layers after the first read the layer below
            if k == 0:
                n_in = X.shape[1]
            c = nn.GRUCell(n_in, self.hidden)
            for p in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"]:
                getattr(c, p).data.copy_(getattr(self.net.gru, f"{p}_l{k}").data)
            cells.append(c.eval())
        out = self.net.out.eval()
        mu, sd = torch.from_numpy(self.x_mu), torch.from_numpy(self.x_sd)
        Xt = torch.from_numpy(X[:n].astype(np.float32))
        h = [torch.zeros(1, self.hidden) for _ in cells]
        t0 = time.perf_counter()
        for t in range(n):
            z = ((Xt[t % len(Xt)] - mu) / sd)[None]
            for k, c in enumerate(cells):
                h[k] = c(z, h[k])
                z = h[k]
            _ = out(z)
        dt = 1e6 * (time.perf_counter() - t0) / n
        torch.set_num_threads(threads)
        return dt


def _r2(y_true, y_pred):
    sse = ((y_true - y_pred) ** 2).sum(0)
    sst = ((y_true - y_true.mean(0)) ** 2).sum(0)
    return float((1 - sse / sst).mean())
