
#%% imports
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

from hmmlearn.hmm import GaussianHMM
import yfinance as yf
from sklearn.preprocessing import StandardScaler

#%% Parameters
TICKER = "AAPL"
START_DATE = "2015-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")
N_STATES_TRY = [2, 3, 4, 5]
RANDOM_STATE = 42
RESULTS_DIR = "hmm_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

#%% Part 1: Download prices

def download_prices(ticker, start, end):
    print(f"Downloading {ticker} from {start} to {end}...")
    data = yf.download(
        ticker, start=start, end=end, progress=False,
        auto_adjust=False
    )
    if data.empty:
        raise RuntimeError("No data downloaded; check ticker or internet.")
    return data.dropna()

raw = download_prices(TICKER, START_DATE, END_DATE)
raw.to_csv(os.path.join(RESULTS_DIR, f"{TICKER}_raw.csv"))

# Use 'Close'
prices = raw["Close"].copy()
returns = np.log(prices).diff().dropna()

print(f"Downloaded {len(prices)} price rows, {len(returns)} return rows.")

#%% Plots

plt.figure(figsize=(12,4))
plt.title(f"{TICKER} Close Price")
plt.plot(prices.index, prices.values)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "price_series.png"))
plt.close()

plt.figure(figsize=(12,4))
plt.title(f"{TICKER} Log Returns")
plt.plot(returns.index, returns.values)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "returns_series.png"))
plt.close()

#%% Prepare scaled observations
obs = returns.values.reshape(-1,1)
scaler = StandardScaler()
obs_scaled = scaler.fit_transform(obs)

#%% Fit HMM & compute AIC/BIC

def fit_hmm(obs, n_states, random_state=RANDOM_STATE, n_iter=200):
    model = GaussianHMM(
        n_components=n_states,
        covariance_type='full',
        n_iter=n_iter,
        random_state=random_state
    )
    model.fit(obs)
    logL = model.score(obs)

    n = obs.shape[0]
    n_features = obs.shape[1]
    k = n_states

    params = k*n_features*2 + k*(k-1) + (k-1)

    bic = -2*logL + params * np.log(n)
    aic = -2*logL + 2*params

    return model, logL, aic, bic

results = []
for k in N_STATES_TRY:
    print(f"Fitting HMM with {k} states...")
    try:
        model, logL, aic, bic = fit_hmm(obs_scaled, k)
        results.append({
            "n_states": k,
            "model": model,
            "logL": logL,
            "AIC": aic,
            "BIC": bic
        })
        print(f"Done: logL={logL:.2f}, AIC={aic:.2f}, BIC={bic:.2f}")
    except Exception as e:
        print(f"FAILED for {k} states: {e}")

res_df = pd.DataFrame(results)
res_df.to_csv(os.path.join(RESULTS_DIR, "model_selection.csv"), index=False)

best = min(results, key=lambda r: r["BIC"])
best_model = best["model"]
best_k = best["n_states"]

print(f"Selected best model: {best_k} states")

#%% Analyze model parameters

means = best_model.means_.flatten()
covs  = best_model.covars_.flatten()

param_table = pd.DataFrame({
    "state": np.arange(best_k),
    "mean_scaled": means,
    "var_scaled": covs
})

# Convert back to original scale
means_orig = scaler.inverse_transform(means.reshape(-1,1)).flatten()
vars_orig = covs * (scaler.scale_**2)

param_table["mean"] = means_orig
param_table["var"]  = vars_orig
param_table.to_csv(os.path.join(RESULTS_DIR, "state_parameters.csv"), index=False)

print(param_table)

startprob = best_model.startprob_
transmat = best_model.transmat_

#%% Decode hidden states

hidden_states = best_model.predict(obs_scaled)
order = np.argsort(means)
remap = {old:new for new,old in enumerate(order)}
hidden_states_ordered = np.array([remap[s] for s in hidden_states]).reshape(-1)
hidden_states_ordered = hidden_states_ordered.ravel()

df = pd.DataFrame({
    "price": prices.loc[returns.index].values.ravel(),
    "return": returns.values.ravel(),
    "state": hidden_states_ordered
}, index=returns.index)



#%% Plot returns colored by state

plt.figure(figsize=(14,5))
for s in range(best_k):
    idx = df["state"] == s
    plt.plot(df.index[idx], df["return"][idx], ".", label=f"State {s}")
plt.legend()
plt.title(f"{TICKER} Log Returns by State (k={best_k})")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "returns_by_state.png"))
plt.close()

#%% Price with regime shading

plt.figure(figsize=(14,6))
plt.plot(df.index, df["price"], label="Price")

current_state = df["state"].iloc[0]
start_idx = df.index[0]

for i in range(1, len(df)):
    if df["state"].iloc[i] != current_state:
        plt.axvspan(start_idx, df.index[i-1], alpha=0.15)
        start_idx = df.index[i]
        current_state = df["state"].iloc[i]

plt.title(f"{TICKER} Price with Regimes (k={best_k})")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "price_regimes.png"))
plt.close()

#%% Transition Matrix Heatmap

plt.figure(figsize=(6,4))
plt.imshow(transmat)
plt.colorbar()
plt.xticks(range(best_k))
plt.yticks(range(best_k))
plt.title("Transition Matrix")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "transition_matrix.png"))
plt.close()

#%% Short-term prediction

last_state = hidden_states_ordered[-1]
next_probs = transmat[last_state]
next_state_pred = np.argmax(next_probs)

#%% Write summary

with open(os.path.join(RESULTS_DIR, "summary.txt"), "w") as f:
    f.write(f"Ticker: {TICKER}\n")
    f.write(f"Best model states: {best_k}\n")
    f.write("\nState means & variances (original scale):\n")
    for _, row in param_table.iterrows():
        f.write(
            f"  State {int(row['state'])}: mean={row['mean']:.6f}, var={row['var']:.6f}\n"
        )

    f.write("\nTransition matrix:\n")
    f.write(str(transmat))
    f.write(f"\nLast state: {last_state}\n")
    f.write(f"Next-state probabilities: {next_probs}\n")
    f.write(f"Most likely next state: {next_state_pred}\n")

print("Analysis complete. Results saved in:", RESULTS_DIR)

#%% END
