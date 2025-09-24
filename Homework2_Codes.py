# -*- coding: utf-8 -*-
"""
Created on Wed Sep 24 11:21:25 2025

@author: fiagb
"""

#==============================================================================
#================== IMPORTING THE NECESSARY LIBRARIES =========================
#==============================================================================

import numpy as np
import pandas as pd
import math
import os
from scipy.stats import norm
import matplotlib.pyplot as plt
import statsmodels.api as sm
from math import sqrt, pi, exp



## Set working directory
directory = '/Users/fiagb/OneDrive/Desktop/PhD LIBRARY/FALL 2025/Asymptotic/HW2'
os.chdir(directory)
print(os.getcwd())


#==============================================================================
#============================= PART B Problem 4  ==============================
#==============================================================================


# Part (a) Consistency and n−1/2 rate
np.random.seed(1)

def sim_once(n, beta0):
    X = np.column_stack([np.ones(n), np.random.normal(size=(n, len(beta0)-1))])
    eta = X @ beta0
    p = 1/(1+np.exp(-eta))
    y = np.random.binomial(1, p)
    res = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    return res.params, res.bse, X

beta0 = np.array([-0.5, 1.0, -1.5])
sizes = np.array([200, 400, 800, 1600, 3200])
B = 400

mean_norm_err = []
mean_sq_norm_err = []
se_all = {n: [] for n in sizes}
params_all = {n: [] for n in sizes}
Z_by_n = {n: [] for n in sizes}
coverages = {200: [], 2000: []}

for n in sizes:
    params_list = []
    ses_list = []
    Z_list = []
    for _ in range(B):
        th, se, X = sim_once(n, beta0)
        params_list.append(th)
        ses_list.append(se)
        Z_list.append(np.sqrt(n)*(th - beta0))
        if n in coverages:
            lower = th - 1.96*se
            upper = th + 1.96*se
            coverages[n].append((lower <= beta0) & (beta0 <= upper))
    params_arr = np.array(params_list)
    ses_arr = np.array(ses_list)
    params_all[n] = params_arr
    se_all[n] = ses_arr
    Z_by_n[n] = np.array(Z_list)
    err = params_arr - beta0
    mean_norm_err.append(np.mean(np.linalg.norm(err, axis=1)))
    mean_sq_norm_err.append(np.mean(np.sum(err**2, axis=1)))

mean_norm_err = np.array(mean_norm_err)
mean_sq_norm_err = np.array(mean_sq_norm_err)

logn = np.log(sizes)
log_mean_norm = np.log(mean_norm_err)
log_mean_sq = np.log(mean_sq_norm_err)
slope1 = np.polyfit(logn, log_mean_norm, 1)[0]
slope2 = np.polyfit(logn, log_mean_sq, 1)[0]

plt.figure()
plt.plot(logn, log_mean_norm, marker='o')
plt.xlabel("log n")
plt.ylabel("log E||β̂−β0||")
plt.title(f"Rate plot: slope ≈ {slope1:.3f}")
plt.tight_layout()
plt.show()

plt.figure()
plt.plot(logn, log_mean_sq, marker='o')
plt.xlabel("log n")
plt.ylabel("log E||β̂−β0||^2")
plt.title(f"Rate plot (squared): slope ≈ {slope2:.3f}")
plt.tight_layout()
plt.show()



# Part (b): diagnostics for n = 3200, 1600, 800, 400, 200
def normal_pdf(x, mu, sd):
    return (1/(sd*np.sqrt(2*np.pi))) * np.exp(-0.5*((x-mu)/sd)**2)

n_rep = 3200 # 1600 # 800 # 400 # 200
Z = Z_by_n[n_rep]
SE = se_all[n_rep]
p = Z.shape[1]

# Creating Histogram
for j in range(p):
    z = Z[:, j]
    sd_hat = np.mean(SE[:, j]*np.sqrt(n_rep))
    xs = np.linspace(z.min()*1.1, z.max()*1.1, 300)
    dens = normal_pdf(xs, 0.0, sd_hat)
    plt.figure()
    plt.hist(z, bins=20, density=True, alpha=0.7)
    plt.plot(xs, dens)
    plt.xlabel(f"Z_n{j+1} = sqrt(n)*(β̂_{j+1}-β0_{j+1})")
    plt.ylabel("Density")
    plt.title(f"Histogram with N(0, sd^2) overlay for N={n_rep}, j={j+1}")
    plt.tight_layout()
    plt.show()

# Creating QQ plots using scipy.stats
def qqplot_standardized(z_std, j):
    q = np.linspace(0.01, 0.99, 80)
    th = norm.ppf(q)
    samp = np.quantile(z_std, q)
    plt.figure()
    plt.scatter(th, samp)
    mn = min(th.min(), samp.min())
    mx = max(th.max(), samp.max())
    plt.plot([mn, mx], [mn, mx])
    plt.xlabel("Theoretical N(0,1) quantiles")
    plt.ylabel("Sample quantiles")
    plt.title(f"QQ-plot (standardized) for N={n_rep}, j={j+1}")
    plt.tight_layout()
    plt.show()

for j in range(Z.shape[1]):
    sd_hat = np.mean(SE[:, j]*np.sqrt(n_rep))
    z_std = Z[:, j] / sd_hat
    qqplot_standardized(z_std, j)


# Part (c) Coverage table
# Computing coverage freshly for n=200 and n=2000 with B=200
np.random.seed(2)

def sim_once(n, beta0):
    X = np.column_stack([np.ones(n), np.random.normal(size=(n, len(beta0)-1))])
    eta = X @ beta0
    p = 1/(1+np.exp(-eta))
    y = np.random.binomial(1, p)
    res = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    return res.params, res.bse

beta0 = np.array([-0.5, 1.0, -1.5])
rows = []
for n in [200, 2000]:
    covs = []
    for _ in range(400):
        th, se = sim_once(n, beta0)
        lower = th - 1.96*se
        upper = th + 1.96*se
        covs.append((lower <= beta0) & (beta0 <= upper))
    cov = np.array(covs)
    per_param = cov.mean(axis=0)
    overall = cov.mean()
    l = lower
    rows.append({
        "n": n,
        "Coverage β0": per_param[0],
        "Coverage β1": per_param[1],
        "Coverage β2": per_param[2],
        "Overall mean": overall
    })
coverage_df = pd.DataFrame(rows)
coverage_df

# Recompute (state was reset)
np.random.seed(2)
beta0 = np.array([-0.5, 1.0, -1.5])

def sim_once(n, beta0):
    X = np.column_stack([np.ones(n), np.random.normal(size=(n, len(beta0)-1))])
    p = 1/(1+np.exp(-(X@beta0)))
    y = np.random.binomial(1, p)
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    return fit.params, fit.bse

wald_tables = {}
for n in [200, 2000]:
    ses = []
    for _ in range(400):
        th, se = sim_once(n, beta0)
        ses.append(se)
    ses = np.array(ses)
    mean_se = ses.mean(axis=0)
    ci_true = np.column_stack([beta0 - 1.96*mean_se, beta0 + 1.96*mean_se])
    wald_tables[n] = {"mean_se": mean_se, "ci_true": ci_true}

def format_interval(a, b):
    return f"[{a:.3f}, {b:.3f}]"

param_names = [r"$\beta_0$ (intcpt)", r"$\beta_1$", r"$\beta_2$"]
rows = []
for j, name in enumerate(param_names):
    ci200 = format_interval(wald_tables[200]["ci_true"][j,0], wald_tables[200]["ci_true"][j,1])
    ci2000 = format_interval(wald_tables[2000]["ci_true"][j,0], wald_tables[2000]["ci_true"][j,1])
    rows.append((name, ci200, ci2000))

df = pd.DataFrame(rows, columns=["Parameter", "95% Wald CI at n=200", "95% Wald CI at n=2000"])
df



#==============================================================================
#================================= PROBLEM 5  =================================
#==============================================================================

np.random.seed(22)
beta0 = np.array([0.2, -0.4, 0.8])
p = len(beta0)

def simulate_dataset(n, beta):
    X = np.column_stack([np.ones(n), np.random.normal(size=(n, p-1))])
    mu = np.exp(X @ beta)
    y = np.random.poisson(mu)
    return X, y, mu

def fit_poisson(X, y, robust=False):
    fam = sm.families.Poisson()
    if robust:
        return sm.GLM(y, X, family=fam).fit(cov_type='HC0')
    else:
        return sm.GLM(y, X, family=fam).fit()

def Q_hat(X, beta_hat):
    mu_hat = np.exp(X @ beta_hat)
    return (X.T * mu_hat) @ X / X.shape[0]

def estimate_Q(beta, M=60000):
    X = np.column_stack([np.ones(M), np.random.normal(size=(M, p-1))])
    mu = np.exp(X @ beta)
    return (X.T * mu) @ X / M


# Part (a) 
sizes = [500, 1000, 2000, 3000]
B = 30
Q_true = estimate_Q(beta0, M=60000)
Qinv_true = np.linalg.inv(Q_true)

rows_a = []
fro_Q_dist, fro_cov_dist = [], []

for n in sizes:
    Qs = []
    Z = []
    for _ in range(B):
        X, y, mu = simulate_dataset(n, beta0)
        res = fit_poisson(X, y, robust=False)
        Qs.append(Q_hat(X, res.params))
        Z.append(np.sqrt(n)*(res.params - beta0))
    Qs = np.array(Qs)
    Z = np.array(Z)
    Q_bar = Qs.mean(axis=0)
    S = np.cov(Z.T, bias=False)
    fro_Q = np.linalg.norm(Q_bar - Q_true, ord='fro')
    fro_cov = np.linalg.norm(S - Qinv_true, ord='fro')
    fro_Q_dist.append(fro_Q); fro_cov_dist.append(fro_cov)
    rows_a.append({"n": n, "|| Qhat_bar - Q ||_F": fro_Q, "|| Cov(Z) - Q^{-1} ||_F": fro_cov})

stab_df = pd.DataFrame(rows_a)
stab_df

# Plot
plt.figure()
plt.plot(sizes, fro_Q_dist, marker='o', label=r"$\| \bar Q_n - Q \|_F$")
plt.plot(sizes, fro_cov_dist, marker='s', label=r"$\| \widehat{\mathrm{Cov}}(Z) - Q^{-1} \|_F$")
plt.xscale('log'); plt.yscale('log')
plt.xlabel("n")
plt.ylabel("Frobenius distance (log scale)")
plt.title("Information stabilization and CLT covariance match")
plt.legend()
plt.tight_layout()
plt.show()


# Part (b) robustness
n = 1500
X, y, mu = simulate_dataset(n, beta0)
y_cont = y.copy()
idx = np.random.choice(n, size=int(0.05*n), replace=False)
y_cont[idx] = y_cont[idx] * 50

res_clean = fit_poisson(X, y, robust=False)
res_cont_mb = fit_poisson(X, y_cont, robust=False)
res_cont_rob = fit_poisson(X, y_cont, robust=True)

def summarize_fit(label, res):
    return {
        "fit": label,
        "beta0_hat": res.params[0], "se_beta0": res.bse[0],
        "beta1_hat": res.params[1], "se_beta1": res.bse[1],
        "beta2_hat": res.params[2], "se_beta2": res.bse[2]
    }

robust_df = pd.DataFrame([
    summarize_fit("Clean (MB)", res_clean),
    summarize_fit("Contaminated (MB)", res_cont_mb),
    summarize_fit("Contaminated (HC0)", res_cont_rob),
]).round(4)

robust_df


