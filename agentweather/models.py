"""Three model families behind one interface.

fit(df, outputs)   df = feature frame with targets, training period only
predict(df)        for the row at hour t, returns the prediction for hour t+24

Every prediction, SARIMAX included, is made exactly 24 hours ahead, so scores are comparable.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import feature_names

LIMITS = {"aqi": (0, 500), "precipitation": (0, None), "rain": (0, 1), "humidity": (0, 100),
          "uv_index": (0, None), "wind_speed": (0, None), "wind_sin": (-1, 1), "wind_cos": (-1, 1)}


def clip(pred):
    return pd.DataFrame({c: pred[c].clip(*LIMITS.get(c, (None, None))) for c in pred})


class Naive:
    """The baseline: tomorrow at this hour = today at this hour."""
    name = "naive_24h"

    def __init__(self, outputs):
        self.outputs = outputs

    def predict(self, df):
        return pd.DataFrame({o: df[o] for o in self.outputs})


class Tabular:
    """Classical ML. kind = 'ridge' or 'random_forest'."""

    def __init__(self, kind):
        self.name = kind

    def fit(self, df, outputs):
        self.outputs, self.features = outputs, feature_names(df)
        cols = [f"target_{o}" for o in outputs]
        d = df.dropna(subset=cols)
        if self.name == "ridge":
            model = make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(np.logspace(-1, 4, 11)))
        else:
            model = make_pipeline(SimpleImputer(), RandomForestRegressor(
                n_estimators=150, max_depth=12, min_samples_leaf=8, max_features=0.4,
                n_jobs=-1, random_state=42))
        y = d[cols].to_numpy()
        self.model = model.fit(d[self.features], y[:, 0] if len(cols) == 1 else y)
        return self

    def predict(self, df):
        p = np.asarray(self.model.predict(df[self.features])).reshape(len(df), -1)
        return clip(pd.DataFrame(p, index=df.index, columns=self.outputs))


class Sarimax:
    """Statistical. SARIMAX(1,0,1)(1,0,0,24) plus hour-of-day waves as outside regressors.

    Fitted on the last FIT_DAYS days. Only the fitted numbers are kept; predict() re-runs the
    filter over whatever history it is given, then projects the state 24 steps ahead.
    """
    name = "sarimax"
    FIT_DAYS = 60
    ORDER, SEASONAL = (1, 0, 1), (1, 0, 0, 24)

    @staticmethod
    def _exog(index):
        h = index.hour.to_numpy()
        return np.column_stack([np.ones(len(h))] + [
            f(2 * np.pi * k * h / 24) for k in (1, 2, 3) for f in (np.sin, np.cos)])

    def _model(self, y, index):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        return SARIMAX(y, exog=self._exog(index), order=self.ORDER, seasonal_order=self.SEASONAL)

    def fit(self, df, outputs):
        self.outputs, self.params, self.scale = outputs, {}, {}
        recent = df.iloc[-24 * self.FIT_DAYS:]
        for o in outputs:
            s = recent[f"obs_{o}"]
            mean, sd = float(s.mean()), float(s.std())
            if not np.isfinite(mean):
                raise ValueError(f"no recent observations of {o}")
            self.scale[o] = (mean, sd)
            if not sd > 1e-9:          # a flat series, e.g. no rain at all
                self.params[o] = None
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = self._model((s.to_numpy() - mean) / sd, s.index).fit(disp=False, maxiter=40)
            self.params[o] = np.asarray(r.params)
        return self

    def predict(self, df, steps=C.HORIZON):
        out, future = {}, df.index + pd.Timedelta(hours=steps)
        for o in self.outputs:
            mean, sd = self.scale[o]
            p = self.params[o]
            if p is None:
                out[o] = np.full(len(df), mean)
                continue
            m = self._model((df[f"obs_{o}"].to_numpy() - mean) / sd, df.index)
            r = m.filter(p)
            Z = r.filter_results.design[..., 0]
            T = np.linalg.matrix_power(r.filter_results.transition[..., 0], steps - 1)
            state = r.filter_results.predicted_state[:, 1:]       # state at t+1, known at t
            beta = p[:m.k_exog]
            out[o] = ((Z @ T @ state)[0] + self._exog(future) @ beta) * sd + mean
        return clip(pd.DataFrame(out, index=df.index))


class LSTM:
    """Deep learning. Reads the last 48 hours and predicts the CHANGE from the current value,
    so it starts out equal to the naive baseline and learns to improve on it.
    One network learns all metrics together."""
    name = "lstm"
    SEQ, HIDDEN, EPOCHS, PATIENCE = 48, 64, 25, 4
    INPUTS = ["temperature", "humidity", "pressure", "cloud_cover", "precipitation", "wind_speed",
              "uv_index", "pm2_5", "pm10", "aqi", "rain", "wind_sin", "wind_cos",
              "hour_sin", "hour_cos", "doy_sin", "doy_cos"]

    def _net(self):
        import torch
        from torch import nn

        class Net(nn.Module):
            def __init__(s, n_in, n_out, hidden):
                super().__init__()
                s.lstm = nn.LSTM(n_in, hidden, batch_first=True)
                s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, n_out))
                nn.init.zeros_(s.head[1].weight)
                nn.init.zeros_(s.head[1].bias)

            def forward(s, x):
                return s.head(s.lstm(x)[0][:, -1])
        torch.manual_seed(42)
        return Net(len(self.INPUTS), len(self.all_outputs), self.HIDDEN)

    def _windows(self, df):
        x = ((df[self.INPUTS] - self.mu) / self.sd).fillna(0).to_numpy("float32")
        x = np.vstack([np.repeat(x[:1], self.SEQ - 1, axis=0), x])
        return np.lib.stride_tricks.sliding_window_view(x, self.SEQ, axis=0).transpose(0, 2, 1)

    def fit(self, df, outputs):
        import torch
        self.outputs = self.all_outputs = outputs
        self.mu, sd = df[self.INPUTS].mean(), df[self.INPUTS].std()
        self.sd = sd.where(sd > 1e-6, 1.0)
        t = df[[f"target_{o}" for o in outputs]].set_axis(outputs, axis=1)
        change = (t - df[outputs]) / self.sd[outputs]
        ok = change.notna().to_numpy()
        X, Y = self._windows(df), change.fillna(0).to_numpy("float32")
        rows = np.flatnonzero(ok.any(axis=1))
        cut = int(len(rows) * 0.9)       # newest 10% of TRAINING data decides when to stop
        tr, es = rows[:cut - C.HORIZON], rows[cut:]
        net = self._net()
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        X, Y, M = torch.from_numpy(X.copy()), torch.from_numpy(Y), torch.from_numpy(ok)

        def loss(i):
            return (((net(X[i]) - Y[i]) ** 2) * M[i]).sum() / M[i].sum().clamp(min=1)
        best, wait, keep = np.inf, 0, None
        rng = np.random.default_rng(42)
        for _ in range(self.EPOCHS):
            net.train()
            for i in np.array_split(rng.permutation(tr), max(1, len(tr) // 128)):
                opt.zero_grad()
                loss(i).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                v = float(loss(es))
            if v < best - 1e-4:
                best, wait = v, 0
                keep = {k: p.detach().numpy().copy() for k, p in net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.PATIENCE:
                    break
        self.weights = keep or {k: p.detach().numpy().copy() for k, p in net.state_dict().items()}
        return self

    def predict(self, df):
        import torch
        net = self._net()
        net.load_state_dict({k: torch.from_numpy(v) for k, v in self.weights.items()})
        net.eval()
        with torch.no_grad():
            p = np.vstack([net(torch.from_numpy(b.copy())).numpy()
                           for b in np.array_split(self._windows(df), max(1, len(df) // 2000))])
        p = pd.DataFrame(p, index=df.index, columns=self.all_outputs) * self.sd[self.all_outputs]
        return clip(p + df[self.all_outputs])[self.outputs]

    def for_metric(self, outputs):
        import copy
        m = copy.copy(self)
        m.outputs = outputs
        return m


def to_metric(metric, pred):
    """Model outputs -> one number per hour in the metric's display unit."""
    if metric == "wind_direction":
        return np.rad2deg(np.arctan2(pred["wind_sin"], pred["wind_cos"])) % 360
    s = pred[C.METRICS[metric]["outputs"][0]]
    return s * 100 if metric == "rain_probability" else s


def errors(metric, actual, pred):
    """Prediction error; for wind direction, the shortest way round the compass."""
    e = np.asarray(pred, float) - np.asarray(actual, float)
    return (e + 180) % 360 - 180 if metric == "wind_direction" else e


def score(metric, actual, pred):
    """RMSE, MAE and R². R² is undefined (NaN) when the real values never change."""
    e = errors(metric, actual, pred)
    a = np.asarray(actual, float)
    if metric == "wind_direction":
        r = np.deg2rad(a)
        spread = errors(metric, np.full(len(a), np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean()))), a)
    else:
        spread = a - a.mean()
    total = float((spread ** 2).sum())
    return dict(rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean()),
                r2=1 - float((e ** 2).sum()) / total if total > 1e-9 else float("nan"))
