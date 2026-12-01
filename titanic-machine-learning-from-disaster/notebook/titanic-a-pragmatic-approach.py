# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -_uuid,-scrolled,-trusted
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Titanic: A Pragmatic Approach
# > Not intended to be read by the absolute beginner.
#
# Overview of the problem: https://www.kaggle.com/competitions/titanic
#
# ### Acknowledgments
# This notebook has been heavily influenced by those *great* contributions:
# * [A Data Science Framework: To Achieve 99% Accuracy](https://www.kaggle.com/code/ldfreeman3/a-data-science-framework-to-achieve-99-accuracy) by LD Freeman
# * [Titanic Top 4% with ensemble modeling](https://www.kaggle.com/code/yassineghouzam/titanic-top-4-with-ensemble-modeling) by Yassine Ghouzam
# * [Titanic: 2nd degree families and majority voting](https://www.kaggle.com/code/erikbruin/titanic-2nd-degree-families-and-majority-voting) by Erik Bruin
# * [Pytanic](https://www.kaggle.com/code/headsortails/pytanic) by Heads or Tails
# * [Divide and Conquer [0.82296]](https://www.kaggle.com/code/pliptor/divide-and-conquer-0-82296) by Oscar Takeshita
# * [Titanic [0.82] - [0.83]](https://www.kaggle.com/code/konstantinmasich/titanic-0-82-0-83) by Konstantin

# %% [markdown]
# ## Our data science workflow
# * [**Step 1:** Defining the problem (description and objective)](#step1)
# * [**Step 2:** Gathering the data (automatic downloading)](#step2)
# * [**Step 3:** Performing exploratory data analysis (visualizing data, getting intuition)](#step3)
# * [**Step 4:** Preparing the data for consumption (data cleaning, feature engineering)](#step4)
# * [**Step 5:** Modeling the data (machine learning algorithms, optimizations)](#step5)
# * [**Step 6:** Drawing conclusions](#step6)

# %% [markdown]
# ## Step 1: Defining the problem <a id="step1"></a>
#
# ### Kaggle description (as is)
# The sinking of the RMS Titanic is one of the most infamous shipwrecks in history.  On April 15, 1912, during her maiden voyage, the Titanic sank after colliding with an iceberg, killing 1502 out of 2224 passengers and crew. This sensational tragedy shocked the international community and led to better safety regulations for ships.
#
# One of the reasons that the shipwreck led to such loss of life was that there were not enough lifeboats for the passengers and crew. Although there was some element of luck involved in surviving the sinking, some groups of people were more likely to survive than others, such as women, children, and the upper-class.
#
# In this challenge, we ask you to complete the analysis of what sorts of people were likely to survive. In particular, we ask you to apply the tools of machine learning to predict which passengers survived the tragedy.
#
# ### Objective
# Predict who survived and who did not during the Titanic disaster, based on the features collected for us in the dataset: **BINARY CLASSIFICATION PROBLEM**.
#
# #### Dataset
#
# We denote our *dataset* by $(X,Y) \in \chi^m \times \{0,1\}^m$ where :
# * $\chi$ is an abstract space of feature vectors
# * $X = (x_1, ..., x_m)$ is our vector of $m$ *feature vectors* where $x_i = (x_1^{(i)},...,x_n^{(i)})$
# * $Y = (y_1, ..., y_m)$ is our vector of labels
#
# #### Goal
#
# We wish to find a good *classifier* $h$ mapping a vector in the abstract feature space to a binary output:
# $$\begin{align*}
#   h \colon \chi &\to \{0,1\}\\
#   x &\mapsto y
# \end{align*}$$
#
# *"good"* means we want to have a low *classification error (risk)* $\mathcal{R}(h) = \mathrm{P}(h(x) \neq y)$.
#
# #### Hidden goal
#
# $y$ is distributed according to a *Bernoulli distribution* ($y \in \{0,1\}$), so we write $y|x \sim \mathrm{Bernoulli}(\eta(x))$, where $\eta(x) = \mathrm{P}(y=1|x) = \mathrm{E}(y|x)$.
#
# The problem is we don't have access to the distribution of $y|x$ which makes it hard to find the perfect classifier $\eta$. Our goal is then not only to find a good classifier, but eventually to transform $x$ such that $y|x$ has a more predictable distribution for a potentially good classifier. In other words, we want our model to be able to have good generalization capabilities, as such we will apply a combination of multiple transformations on our dataset $X$.
#
# $X$ will then be mapped to a dataset $\widetilde{X}$ in a standardized feature space $\widetilde{\chi} \subseteq \mathbb{R}^d$ (zero mean and unit variance per feature inside each cross-validation pipeline).
#
# For a more in-depth look at binary classification, feel free to read those notes: https://ocw.mit.edu/courses/18-657-mathematics-of-machine-learning-fall-2015/pages/lecture-notes/.

# %% [markdown]
# ## Step 2: Gathering the data <a id="step2"></a>
# The data is available online as 3 CSV files at [https://www.kaggle.com/competitions/titanic/data](https://www.kaggle.com/competitions/titanic/data).
#
# Let's download them automatically.

# %%
import subprocess
import zipfile
from pathlib import Path

input_dir = Path("../input")
input_dir.mkdir(parents=True, exist_ok=True)

required_files = ("train.csv", "test.csv")
files_on_disk = all((input_dir / filename).is_file() for filename in required_files)

if not files_on_disk:
    # Download the files using your Kaggle credentials (~/.kaggle/kaggle.json or KAGGLE_API_TOKEN)
    result = subprocess.run(
        ["kaggle", "competitions", "download", "-c", "titanic", "-p", str(input_dir)],
        check=False,
    )
    archive = input_dir / "titanic.zip"
    if result.returncode == 0 and archive.is_file():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(input_dir)
        archive.unlink()
        print("Files downloaded and extracted successfully.")
    elif result.returncode == 0:
        print("Files downloaded successfully.")
    else:
        print("An error occurred during download, check your Kaggle API credentials.")
else:
    print("Files are already on disk.")

# %% [markdown]
# ## Step 3: Performing exploratory data analysis <a id="step3"></a>
#
# Kaggle is providing both **train** and **test** sets, we will perform EDA for each one of them.
#
# ### 3.1. Import libraries
#
# **Visualization** is `matplotlib`/`seaborn` based, **data preprocessing** is essentially `pandas` based,  and **modelling** is mostly `scikit-learn` based.

# %%
# Load packages
import sys
import time
import warnings
from pathlib import Path

import IPython
import matplotlib
import numpy as np
import pandas as pd
import scipy as sp
import sklearn

print("Python packages:")
print("-" * 15)
print(f"Python version: {sys.version}")
print(f"pandas version: {pd.__version__}")
print(f"matplotlib version: {matplotlib.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"SciPy version: {sp.__version__}")
print(f"IPython version: {IPython.__version__}")
print(f"scikit-learn version: {sklearn.__version__}")

# Ignore warnings
warnings.filterwarnings("ignore")
print()

# Check the input directory
print("Input directory:")
print("-" * 15)
for entry in sorted(Path("../input").iterdir()):
    print(entry.name)

# %% [markdown]
# ### 3.2. Load the data modelling libraries

# %%
# Common model algorithms
import lightgbm as lgb

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier
from matplotlib.ticker import PercentFormatter
from sklearn import ensemble, model_selection, neighbors

# Common model helpers
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Configure visualization defaults
# %matplotlib inline
plt.style.use("ggplot")
sns.set_style("white")
sns.set_palette("Set2")
plt.rcParams["figure.figsize"] = (18, 4)

# %% [markdown]
# ### 3.3 Meet the data
#
# The dataset is briefly described here: [https://www.kaggle.com/competitions/titanic/data](https://www.kaggle.com/competitions/titanic/data)
#
# It is composed of **10 independent (feature) variables**, **1 passenger identifier** (`PassengerId`, used as the index), and **1 dependent variable** (`Survived`).
#
# **Variable description**
#
# |Variable|Definition|Key|Type|
# |--------|----------|---|----|
# |**Survived**|Survival|0 = No, 1 = Yes|**CATEGORICAL**|
# |**Pclass**|Ticket class|1 = 1st, 2 = 2nd, 3 = 3rd|**ORDINAL**|
# |**Name**|Passenger's name|N/A|**MIXED**|
# |**Sex**|Passenger's sex|N/A|**CATEGORICAL**|
# |**Age**|Passenger's age|N/A|**CONTINUOUS**|
# |**SibSp**|# of siblings / spouses aboard the Titanic|N/A|**DISCRETE**|
# |**Parch**|# of parents / children aboard the Titanic|N/A|**DISCRETE**|
# |**Ticket**|Ticket number|N/A|**MIXED**|
# |**Fare**|Passenger fare|N/A|**CONTINUOUS**|
# |**Cabin**|Cabin number|N/A|**MIXED**|
# |**Embarked**|Port of embarkation|C = Cherbourg, Q = Queenstown, S = Southampton|**CATEGORICAL**|

# %%
train_df = pd.read_csv("../input/train.csv").set_index(keys="PassengerId", drop=True)
test_df = pd.read_csv("../input/test.csv").set_index(keys="PassengerId", drop=True)

# %% [markdown]
# #### Samples

# %%
train_df.sample(10)

# %% [markdown]
# #### Simple statistics from the train set
# 891 samples.

# %%
train_df.describe(include="all")

# %% [markdown]
# #### Simple statistics from the test set
# 418 samples.

# %%
test_df.describe(include="all")


# %% [markdown]
# 891 training samples to predict 418 test samples is a **2.13** ratio (~68% / 32% split); with fewer than 900 labeled rows, there is a high risk of overfitting the train set.

# %% [markdown]
# ### 3.4 Missing data
# Let's have a quick look at missing data on both sets.

# %%
def plot_missing_values(dataset):
    """Plot the proportion of missing values per feature of a dataset.

    :param dataset: pandas DataFrame
    """
    missing_data_percent = [x / len(dataset) for x in dataset.isna().sum()]
    data_percent = [1 - x for x in missing_data_percent]

    _, axs = plt.subplots(1, 1, figsize=(18, 4))
    plt.bar(dataset.columns.to_numpy(), data_percent, color="#84B044", linewidth=0)
    plt.bar(
        dataset.columns.to_numpy(),
        missing_data_percent,
        bottom=data_percent,
        color="#E76C5D",
        linewidth=0,
    )

    axs.yaxis.set_major_formatter(PercentFormatter(xmax=1))


# %% [markdown]
# #### Train set

# %%
train_df.isna().sum().to_frame("Missing values").transpose()

# %%
plot_missing_values(train_df)

# %% [markdown]
# #### Test set

# %%
test_df.isna().sum().to_frame("Missing values").transpose()

# %%
plot_missing_values(test_df)

# %% [markdown]
# `Age` and `Cabin` have quite a lot of missing values in both datasets, we will have to deal with those later.

# %% [markdown]
# ### 3.5 Exploring numerical features
# Let's plot the **Pearson's correlation matrix** of the raw numerical features to get a sense of linear correlations between them.
#
# The coefficients of the matrix for variables $X$ and $Y$ are computed as follows:
#
# $$\rho _{X,Y}={\frac {\operatorname {cov} (X,Y)}{\sigma _{X}\sigma _{Y}}}={\frac {\operatorname {E} [(X-\mu _{X})(Y-\mu _{Y})]}{\sigma _{X}\sigma _{Y}}}$$
#
# It means that variables show a strong linear correlation if the absolute value of the coefficient is close to one.

# %%
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

corr_train = train_df[["Age", "Fare", "Parch", "SibSp", "Survived"]].corr()
corr_test = test_df[["Age", "Fare", "Parch", "SibSp"]].corr()

# Generate masks for the upper triangles
mask_train = np.zeros_like(corr_train, dtype=bool)
mask_train[np.triu_indices_from(mask_train)] = True

mask_test = np.zeros_like(corr_test, dtype=bool)
mask_test[np.triu_indices_from(mask_test)] = True

# Generate a custom diverging colormap
cmap = sns.diverging_palette(220, 10, as_cmap=True)

# Draw the train set heatmap with the mask and correct aspect ratio
sns.heatmap(
    corr_train,
    ax=ax1,
    mask=mask_train,
    cmap=cmap,
    vmax=0.5,
    center=0,
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.5},
    annot=True,
    fmt=".2f",
)
ax1.set_title("Pearson's correlation matrix of train set")

# Draw the test heatmap with the mask and correct aspect ratio
sns.heatmap(
    corr_test,
    ax=ax2,
    mask=mask_test,
    cmap=cmap,
    vmax=0.5,
    center=0,
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.5},
    annot=True,
    fmt=".2f",
)
ax2.set_title("Pearson's correlation matrix of test set")

# %% [markdown]
# Three remarks:
# * among these four numerical features, `Fare` has the strongest linear correlation with `Survived` (`0.26`), making it an informative predictor (ordinal `Pclass`, analyzed below, has `-0.34`) ;
# * `Parch` and `SibSp` show a moderate positive linear correlation (`0.41` on train, `0.31` on test), so it might be a good idea to combine those features ;
# * `Age` shows noticeably different correlation coefficients between the train set and the test set (including with `Fare`: `0.10` on train vs. `0.34` on test).
#
# Because of that last remark, we will try to get more insights by computing the **Jensen-Shannon divergence** (in nats) between the empirical feature distributions of the train set and the test set via bootstrap resampling over shared bins/categories. It is a symmetric, bounded measure of divergence between two probability distributions based on the **Kullback-Leibler divergence** well-known in information theory.
#
# It is defined as:
#
# $${{\rm {JSD}}}(P\parallel Q)={\frac  {1}{2}}D_{\mathrm {KL}}(P\parallel M)+{\frac  {1}{2}}D_{\mathrm {KL}}(Q\parallel M)$$
#
# where $M={\frac  {1}{2}}(P+Q)$ and $D_{\mathrm {KL}}$ is the KL divergence.

# %%
from scipy.spatial.distance import jensenshannon


def JSD(P, Q, *, discrete=False, bins="fd", n_iter=1000, seed=42):
    """Bootstrap the Jensen-Shannon divergence (in nats) between two 1D samples.

    :param P: observations from sample 1
    :param Q: observations from sample 2
    :param discrete: whether the feature takes discrete category/count values
    :param bins: histogram binning rule when discrete is False
    :param n_iter: number of bootstrap resamples
    :param seed: random seed for reproducibility
    :return: list of bootstrap JSD values (in nats)
    """
    rng = np.random.default_rng(seed)
    p_arr = np.asarray(P)
    q_arr = np.asarray(Q)

    if discrete:
        categories = np.union1d(np.unique(p_arr), np.unique(q_arr))
        results = []
        for _ in range(n_iter):
            p_sample = rng.choice(p_arr, size=len(p_arr), replace=True)
            q_sample = rng.choice(q_arr, size=len(q_arr), replace=True)
            p_prob = np.array([(p_sample == c).sum() for c in categories], dtype=float) / len(
                p_sample
            )
            q_prob = np.array([(q_sample == c).sum() for c in categories], dtype=float) / len(
                q_sample
            )
            results.append(float(jensenshannon(p_prob, q_prob) ** 2))
        return results

    edges = np.histogram_bin_edges(np.concatenate([p_arr, q_arr]), bins=bins)
    results = []
    for _ in range(n_iter):
        p_sample = rng.choice(p_arr, size=len(p_arr), replace=True)
        q_sample = rng.choice(q_arr, size=len(q_arr), replace=True)
        p_hist, _ = np.histogram(p_sample, bins=edges)
        q_hist, _ = np.histogram(q_sample, bins=edges)
        p_prob = p_hist / p_hist.sum()
        q_prob = q_hist / q_hist.sum()
        results.append(float(jensenshannon(p_prob, q_prob) ** 2))

    return results


# %% [markdown]
# ### Univariate analysis
# Let's first analyze features individually.
#
# #### Age

# %%
# Age vs Survived
g = sns.FacetGrid(train_df, col="Survived", height=4, aspect=2)
g = g.map(sns.histplot, "Age", kde=True, stat="density", color="#D66A84")

# %% [markdown]
# Even though it just looks like sums of Gaussian distributions, we can clearly observe the impact of `Age` on `Survival` with *very young passengers* and *probably parents passengers* having more chance to survive. (remember that about 20% of the data is missing)
#
# Let's now see how the test set is distributed compared to the train set.

# %%
# Train set vs Test set
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.histplot(train_df["Age"].dropna(), ax=ax1, kde=True, stat="density", color="#D66A84")
ax1.set_title("Train set")

sns.histplot(test_df["Age"].dropna(), ax=ax2, kde=True, stat="density", color="#D66A84")
ax2.set_title("Test set")

# %% [markdown]
# Passengers aged 20-30 make up **41.9%** of known test-set ages and have a **35.5%** training survival rate (close to the 38.4% overall baseline), so `Age` alone offers limited linear separation outside young children.
#
# Let's compute the JS divergence for `Age`, we will compare this value later with other features.

# %%
age_jsd = JSD(train_df["Age"].dropna().to_numpy(), test_df["Age"].dropna().to_numpy())
print("Jensen-Shannon divergence of Age:", np.mean(age_jsd))
print("Standard deviation:", np.std(age_jsd))

# %% [markdown]
# **Conclusion:** to use `Age`, we will have to impute 20% missing data (not that easy), create bins to avoid overfitting and/or mix it with other features.

# %% [markdown]
# #### Fare

# %%
# Fare vs Survived
g = sns.FacetGrid(train_df, col="Survived", height=4, aspect=2)
g = g.map(sns.histplot, "Fare", kde=True, stat="density", color="#25627D")

# %%
_, ax = plt.subplots(figsize=(18, 4))

sns.histplot(
    train_df["Fare"],
    ax=ax,
    kde=True,
    stat="density",
    color="#25627D",
    label=f"Skewness : {train_df['Fare'].skew():.2f}",
)
ax.legend(loc="best")

# %% [markdown]
# The `Fare` feature is right-skewed, if we want to make discriminant bins we'll have to address this concern later.
#
# The skewness of a random variable $X$ is the third standardized moment $\gamma _{1}$, defined as:
#
# $${\displaystyle \gamma _{1}=\operatorname {E} \left[\left({\frac {X-\mu }{\sigma }}\right)^{3}\right]={\frac {\mu _{3}}{\sigma ^{3}}}={\frac {\operatorname {E} \left[(X-\mu )^{3}\right]}{\ \ \ (\operatorname {E} \left[(X-\mu )^{2}\right])^{3/2}}}={\frac {\kappa _{3}}{\kappa _{2}^{3/2}}}}$$
#
# Let's now see how the test set is distributed compared to the train set.

# %%
# Train set vs Test set
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.histplot(train_df["Fare"].dropna(), ax=ax1, kde=True, stat="density", color="#25627D")
ax1.set_title("Train set")

sns.histplot(test_df["Fare"].dropna(), ax=ax2, kde=True, stat="density", color="#25627D")
ax2.set_title("Test set")

# %% [markdown]
# `Fare` looks almost evenly distributed between the train set and the test set.
#
# Let's compute the JS divergence for `Fare`, we will compare this value later with other features.

# %%
fare_jsd = JSD(train_df["Fare"].dropna().to_numpy(), test_df["Fare"].dropna().to_numpy())
print("Jensen-Shannon divergence of Fare:", np.mean(fare_jsd))
print("Standard deviation:", np.std(fare_jsd))

# %% [markdown]
# **Conclusion:** to use `Fare`, we will have to impute 1 missing value, fix the tailed distribution and create bins to avoid overfitting and/or mix it with other features.

# %% [markdown]
# #### Parch

# %%
palette6 = ["#F6B5A4", "#EB7590", "#C8488A", "#872E93", "#581D7F", "#3A1353"]
# Parch vs Survived
g = sns.catplot(
    x="Parch",
    y="Survived",
    hue="Parch",
    legend=False,
    saturation=5,
    height=4,
    aspect=4,
    data=train_df,
    kind="bar",
    palette=sns.blend_palette(palette6, n_colors=train_df["Parch"].nunique()),
)
g.despine(left=True)
g = g.set_ylabels("Survival probability")

# %% [markdown]
# At first glance, passengers with a small family aboard (`Parch` = 1 or 2) had higher survival rates than solo travelers, though `Parch` = 3 and 5 have wide 95% confidence intervals due to tiny sample sizes ($n = 5$ each).
#
# Let's now see how the test set is distributed compared to the training set.

# %%
# Train set vs Test set
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.histplot(train_df["Parch"], ax=ax1, kde=True, stat="density", color="#84B044")
ax1.set_title("Train set")

sns.histplot(test_df["Parch"], ax=ax2, kde=True, stat="density", color="#84B044")
ax2.set_title("Test set")

# %% [markdown]
# `Parch` is closely aligned in overall marginal distribution between both sets (with minor differences only in rare large-family counts such as `Parch = 9` in the test set).
#
# Let's compute the discrete JS divergence for `Parch`, we will compare this value later with other features.

# %%
parch_jsd = JSD(train_df["Parch"].to_numpy(), test_df["Parch"].to_numpy(), discrete=True)
print("Jensen-Shannon divergence of Parch:", np.mean(parch_jsd))
print("Standard deviation:", np.std(parch_jsd))

# %% [markdown]
# **Conclusion:** we can use `Parch` as is or mix it with other features.

# %% [markdown]
# #### SibSp

# %%
palette7 = ["#F7BBA6", "#ED8495", "#E05286", "#A73B8F", "#6F2597", "#511B75", "#37114E"]
# SibSp feature vs Survived
g = sns.catplot(
    x="SibSp",
    y="Survived",
    hue="SibSp",
    legend=False,
    saturation=5,
    height=4,
    aspect=4,
    data=train_df,
    kind="bar",
    palette=sns.blend_palette(palette7, n_colors=train_df["SibSp"].nunique()),
)
g.despine(left=True)
g = g.set_ylabels("Survival probability")

# %% [markdown]
# Passengers traveling with **1 or 2** siblings/spouses (`53.6%` and `46.4%` survival) had a higher chance of survival than solo travelers (`SibSp = 0`, `34.5%`) or larger families (`SibSp >= 3`, $\le 25\%$).
#
# Let's now see how the test set is distributed compared to the training set.

# %%
# Train set vs Test set
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.histplot(train_df["SibSp"], ax=ax1, kde=True, stat="density", color="#E76C5D")
ax1.set_title("Train set")

sns.histplot(test_df["SibSp"], ax=ax2, kde=True, stat="density", color="#E76C5D")
ax2.set_title("Test set")

# %% [markdown]
# `SibSp` is likewise very closely distributed between the train set and the test set.
#
# Let's compute the discrete JS divergence for `SibSp`, we will compare this value later with other features.

# %%
sibsp_jsd = JSD(train_df["SibSp"].to_numpy(), test_df["SibSp"].to_numpy(), discrete=True)
print("Jensen-Shannon divergence of SibSp:", np.mean(sibsp_jsd))
print("Standard deviation:", np.std(sibsp_jsd))

# %% [markdown]
# **Conclusion:** we can use `SibSp` as is or mix it with other features.

# %% [markdown]
# #### Differences between the distributions of the train set and the test set
# By looking at the JS divergence, we can tell how the distributions of individual features differ: continuous `Fare` and `Age` exhibit higher train-test divergence than discrete `Parch` and `SibSp`. Keep in mind that some sampling divergence is expected on finite splits.

# %%
palette4 = ["#F19A9B", "#D54D88", "#7B2A95", "#461765"]
_, ax = plt.subplots(figsize=(18, 4))
jsd = pd.DataFrame(
    np.column_stack([age_jsd, fare_jsd, parch_jsd, sibsp_jsd]),
    columns=["Age", "Fare", "Parch", "SibSp"],
)
sns.boxplot(data=jsd, ax=ax, orient="h", linewidth=1, saturation=5, palette=palette4)
ax.set_title("Jensen-Shannon divergences of numerical features")

# %% [markdown]
# ### Bivariate analysis
# Let's then see if there is an impact of a feature on another.
#
# #### Age vs Fare

# %%
plt.figure(figsize=(18, 4))
plt.scatter(train_df["Age"], train_df["Fare"], c=train_df["Survived"].to_numpy(), cmap="cool")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.title("Age vs Fare")

# %%
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.regplot(x="Age", y="Fare", ax=ax1, data=train_df)
ax1.set_title("Train set")
sns.regplot(x="Age", y="Fare", ax=ax2, data=test_df)
ax2.set_title("Test set")

# %%
print("PCC for the train set: ", corr_train["Age"]["Fare"])
print("PCC for the test set: ", corr_test["Age"]["Fare"])

# %% [markdown]
# **Conclusion:** `Age` and `Fare` tend to be much more linearly correlated on the test set than on the train set (remember that the `Fare` distribution is skewed though).

# %% [markdown]
# #### Age vs Parch

# %%
plt.figure(figsize=(18, 4))
plt.scatter(train_df["Age"], train_df["Parch"], c=train_df["Survived"].to_numpy(), cmap="cool")
plt.xlabel("Age")
plt.ylabel("Parch")
plt.title("Age vs Parch")

# %%
palette8 = [
    "#F8C1A8",
    "#EF9198",
    "#E8608A",
    "#C0458A",
    "#8F3192",
    "#63218F",
    "#4B186C",
    "#33104A",
]
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.boxplot(
    y="Age",
    x="Parch",
    hue="Parch",
    legend=False,
    ax=ax1,
    data=train_df,
    linewidth=1,
    saturation=5,
    palette=sns.blend_palette(palette7, n_colors=train_df["Parch"].nunique()),
)
ax1.set_title("Train set")
sns.boxplot(
    y="Age",
    x="Parch",
    hue="Parch",
    legend=False,
    ax=ax2,
    data=test_df,
    linewidth=1,
    saturation=5,
    palette=sns.blend_palette(palette8, n_colors=test_df["Parch"].nunique()),
)
ax2.set_title("Test set")

# %%
print("PCC for the train set: ", corr_train["Age"]["Parch"])
print("PCC for the test set: ", corr_test["Age"]["Parch"])

# %% [markdown]
# **Conclusion:** there are noticeable differences on the distributions of those features between the train set and the test set. It can be stabilized by making age bins though.

# %% [markdown]
# #### Fare vs Parch

# %%
plt.figure(figsize=(18, 4))
plt.scatter(train_df["Fare"], train_df["Parch"], c=train_df["Survived"].to_numpy(), cmap="cool")
plt.xlabel("Fare")
plt.ylabel("Parch")
plt.title("Fare vs Parch")

# %%
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.boxplot(
    y="Fare",
    x="Parch",
    hue="Parch",
    legend=False,
    ax=ax1,
    data=train_df,
    linewidth=1,
    saturation=5,
    palette=sns.blend_palette(palette7, n_colors=train_df["Parch"].nunique()),
)
ax1.set_title("Train set")
sns.boxplot(
    y="Fare",
    x="Parch",
    hue="Parch",
    legend=False,
    ax=ax2,
    data=test_df,
    linewidth=1,
    saturation=5,
    palette=sns.blend_palette(palette8, n_colors=test_df["Parch"].nunique()),
)
ax2.set_title("Test set")

# %%
print("PCC for the train set: ", corr_train["Fare"]["Parch"])
print("PCC for the test set: ", corr_test["Fare"]["Parch"])

# %% [markdown]
# **Conclusion:** although they have similar correlation coefficients, distributions differ between both sets.

# %% [markdown]
# #### Fare vs SibSp

# %%
plt.figure(figsize=(18, 4))
plt.scatter(train_df["Fare"], train_df["SibSp"], c=train_df["Survived"].to_numpy(), cmap="cool")
plt.xlabel("Fare")
plt.ylabel("SibSp")
plt.title("Fare vs SibSp")

# %%
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.boxplot(
    y="Fare",
    x="SibSp",
    hue="SibSp",
    legend=False,
    ax=ax1,
    data=train_df,
    linewidth=1,
    saturation=5,
    palette=sns.blend_palette(palette7, n_colors=train_df["SibSp"].nunique()),
)
ax1.set_title("Train set")
sns.boxplot(
    y="Fare",
    x="SibSp",
    hue="SibSp",
    legend=False,
    ax=ax2,
    data=test_df,
    linewidth=1,
    saturation=5,
    palette=sns.blend_palette(palette8, n_colors=test_df["SibSp"].nunique()),
)
ax2.set_title("Test set")

# %%
print("PCC for the train set: ", corr_train["Fare"]["SibSp"])
print("PCC for the test set: ", corr_test["Fare"]["SibSp"])

# %% [markdown]
# **Conclusion:** although they have similar correlation coefficients, distributions differ between both sets.

# %% [markdown]
# #### Parch vs SibSp

# %%
plt.figure(figsize=(18, 4))
plt.scatter(train_df["Parch"], train_df["SibSp"], c=train_df["Survived"].to_numpy(), cmap="cool")
plt.xlabel("Parch")
plt.ylabel("SibSp")
plt.title("Parch vs SibSp")

# %%
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.boxplot(
    y="Parch",
    x="SibSp",
    hue="SibSp",
    legend=False,
    ax=ax1,
    data=train_df,
    linewidth=1,
    saturation=5,
    palette=sns.blend_palette(palette7, n_colors=train_df["SibSp"].nunique()),
)
ax1.set_title("Train set")
sns.boxplot(
    y="Parch",
    x="SibSp",
    hue="SibSp",
    legend=False,
    ax=ax2,
    data=test_df,
    linewidth=1,
    saturation=5,
    palette=sns.blend_palette(palette8, n_colors=test_df["SibSp"].nunique()),
)
ax2.set_title("Test set")

# %%
print("PCC for the train set: ", corr_train["Parch"]["SibSp"])
print("PCC for the test set: ", corr_test["Parch"]["SibSp"])

# %% [markdown]
# **Conclusion:** distributions look quite the same with strong correlation coefficients, we will combine them later.

# %% [markdown]
# ### 3.6 Exploring categorical features
#
# ### Univariate analysis
#
# Let's first analyze features individually.
#
# #### Embarked

# %%
palette3 = ["#EE8695", "#A73B8F", "#501B73"]
# Embarked feature vs Survived
g = sns.catplot(
    x="Embarked",
    y="Survived",
    hue="Embarked",
    legend=False,
    saturation=5,
    height=4,
    aspect=4,
    data=train_df,
    kind="bar",
    palette=palette3,
)
g.despine(left=True)
g = g.set_ylabels("Survival probability")

# %% [markdown]
# It's curious how an embarkment has an influence on `Survival`, this must be related to another feature and we'll dive in with bivariate analysis.

# %%
# Train set vs Test set
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

train_df["Embarked"].value_counts().plot(kind="barh", ax=ax1)
ax1.set_title("Train set")

test_df["Embarked"].value_counts().plot(kind="barh", ax=ax2)
ax2.set_title("Test set")

# %% [markdown]
# Quite similar distributions between the train set and the test set as we can see.
#
# **Conclusion:** we can use `Embarked` as is or mix it with other features.

# %% [markdown]
# #### Sex
# Everyone watched *Titanic*, we all know that women were more likely to survive this disaster.

# %%
palette2 = ["#EE8695", "#A73B8F"]
# Sex feature vs Survived
g = sns.catplot(
    x="Sex",
    y="Survived",
    hue="Sex",
    legend=False,
    saturation=5,
    height=4,
    aspect=4,
    data=train_df,
    kind="bar",
    palette=palette2,
)
g.despine(left=True)
g = g.set_ylabels("Survival probability")

# %%
# Train set vs Test set
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

train_df["Sex"].value_counts().plot(kind="barh", ax=ax1)
ax1.set_title("Train set")

test_df["Sex"].value_counts().plot(kind="barh", ax=ax2)
ax2.set_title("Test set")

# %% [markdown]
# Quite similar distributions between the train set and the test set as we can see.
#
# **Conclusion:** we can use `Sex` as is or mix it with other features.

# %% [markdown]
# #### Pclass

# %%
# Pclass feature vs Survived
g = sns.catplot(
    x="Pclass",
    y="Survived",
    hue="Pclass",
    legend=False,
    saturation=5,
    height=4,
    aspect=4,
    data=train_df,
    kind="bar",
    palette=palette3,
)
g.despine(left=True)
g = g.set_ylabels("Survival probability")

# %% [markdown]
# Wealthier passengers had more influence on the Titanic, it appears that they were more likely to find a place on a lifeboat.

# %%
# Train set vs Test set
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

train_df["Pclass"].value_counts().plot(kind="barh", ax=ax1)
ax1.set_title("Train set")

test_df["Pclass"].value_counts().plot(kind="barh", ax=ax2)
ax2.set_title("Test set")

# %% [markdown]
# Quite similar distributions between the train set and the test set as we can see.
#
# **Conclusion:** we can use `Pclass` as is or mix it with other features.

# %% [markdown]
# ### Bivariate analysis
# Let's then see if there is an impact of a feature on another.
#
# #### Continuous and categorical variables
#
# When dealing with continuous and categorical variables, we can look at statistical significance through one-way variance analysis (**ANOVA**).
#
# If we denote by $k_{g,i}$ the $i$-th observation of the continuous variable in group $g$, $n_g$ the number of observations in group $g$, $T$ the grand sum of the continuous variable across all $N = \sum_g n_g$ observations, we can define $SS_{\text{between}}$ the *Sum of Squares Between*:
#
# $$SS_{\text{between}} = \sum_{g} \frac{\left(\sum_{i=1}^{n_g} k_{g,i}\right)^2}{n_g} - \frac{T^2}{N}$$
#
# If we denote by $Y$ a value of the continuous variable ; we can define $SS_{\text{total}}$ the *Sum of Squares Total*:
#
# $$SS_{\text{total}} = \sum Y^2 - \frac{T^2}{N}$$
#
# We then have access to the *effect size* $\eta^2$ which tells us the proportion of variance explained by the categorical group:
#
# $$\eta^2 = \frac{SS_{\text{between}}}{SS_{\text{total}}}$$
#
# For the value of $\eta^2$, we refer to *Cohen's (1988) $\eta^2$* benchmarks:
# * Small effect: 0.01
# * Medium effect: 0.059
# * Large effect: 0.138

# %%
import statsmodels.api as sm
from statsmodels.formula.api import ols


def compute_anova(dataset, group, weight):
    """Compute one-way ANOVA effect size (eta-squared).

    :param dataset: pandas DataFrame
    :param group: categorical feature name
    :param weight: continuous feature name
    :return: eta-squared effect size
    """
    mod = ols(f"{weight} ~ C({group})", data=dataset).fit()
    aov_table = sm.stats.anova_lm(mod, typ=2)
    return aov_table["sum_sq"].iloc[0] / (aov_table["sum_sq"].iloc[0] + aov_table["sum_sq"].iloc[1])


# %% [markdown]
# #### Categorical and discrete variables
# When dealing with two categorical or discrete variables, we can test statistical independence through Pearson's $\chi^2$ contingency test.
#
# In its general statement, if there are $r$ rows and $c$ columns in the contingency table, the *expected frequency* for cell $(i, j)$ under independence is:
#
# $$E_{{i,j}}=Np_{{i\cdot }}p_{{\cdot j}}$$
#
# where $N$ is the total sample size, and:
#
# $$p_{{i\cdot }}={\frac  {O_{{i\cdot }}}{N}}=\sum _{{j=1}}^{c}{\frac  {O_{{i,j}}}{N}}$$
#
# is the fraction of observations of type $i$ ignoring the column attribute, and:
#
# $${\displaystyle p_{\cdot j}={\frac {O_{\cdot j}}{N}}=\sum _{i=1}^{r}{\frac {O_{i,j}}{N}}}$$
#
# is the fraction of observations of type $j$ ignoring the row attribute. The term *frequencies* refers to absolute counts rather than normalized proportions.
#
# The value of the test-statistic is:
#
# $$\chi ^{2}=\sum _{{i=1}}^{{r}}\sum _{{j=1}}^{{c}}{(O_{{i,j}}-E_{{i,j}})^{2} \over E_{{i,j}}} = N\sum _{{i,j}}p_{{i\cdot }}p_{{\cdot j}}\left({\frac  {(O_{{i,j}}/N)-p_{{i\cdot }}p_{{\cdot j}}}{p_{{i\cdot }}p_{{\cdot j}}}}\right)^{2}$$
#
# The null hypothesis $H_0$ is that the two variables are independent ($H_0$ rejected if $p \leq 0.05$). Note that for `Parch` and `SibSp`, rare large-family counts ($\ge 3$) yield expected cell counts $< 5$, so asymptotic $\chi^2$ $p$-values on those tables are approximate.

# %%
from scipy.stats import chi2_contingency


def chisq(dataset, c1, c2):
    """Perform the Chi-squared independence test.

    :param dataset: pandas DataFrame
    :param c1: feature 1
    :param c2: feature 2
    """
    ctsum = pd.crosstab(dataset[c2], dataset[c1])
    result = chi2_contingency(ctsum)

    print("Chi^2:", result.statistic)
    print("p-value:", result.pvalue)
    print("Degrees of freedom:", result.dof)


# %% [markdown]
# #### Embarked vs Age

# %%
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.boxplot(
    y="Age",
    x="Embarked",
    hue="Embarked",
    hue_order=["S", "C", "Q"],
    legend=False,
    ax=ax1,
    data=train_df,
    linewidth=1,
    saturation=5,
    order=["S", "C", "Q"],
    palette=palette3,
)
ax1.set_title("Train set")
sns.boxplot(
    y="Age",
    x="Embarked",
    hue="Embarked",
    hue_order=["S", "C", "Q"],
    legend=False,
    ax=ax2,
    data=test_df,
    linewidth=1,
    saturation=5,
    order=["S", "C", "Q"],
    palette=palette3,
)
ax2.set_title("Test set")

# %%
train_esq_sm = compute_anova(train_df, "Embarked", "Age")
test_esq_sm = compute_anova(test_df, "Embarked", "Age")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)

# %% [markdown]
# For the **train set**, the effect of `Embarked` on `Age` is **low** (0.0018).
#
# For the **test set**, the effect of `Embarked` on `Age` is **low/medium** (0.0327).
#
# **Conclusion:** the effect of `Embarked` on `Age` differs by about **3.1%** between the two sets.

# %% [markdown]
# #### Embarked vs Fare

# %%
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.boxplot(
    y="Fare",
    x="Embarked",
    hue="Embarked",
    hue_order=["S", "C", "Q"],
    legend=False,
    ax=ax1,
    data=train_df,
    linewidth=1,
    saturation=5,
    order=["S", "C", "Q"],
    palette=palette3,
)
ax1.set_title("Train set")
sns.boxplot(
    y="Fare",
    x="Embarked",
    hue="Embarked",
    hue_order=["S", "C", "Q"],
    legend=False,
    ax=ax2,
    data=test_df,
    linewidth=1,
    saturation=5,
    order=["S", "C", "Q"],
    palette=palette3,
)
ax2.set_title("Test set")

# %%
train_esq_sm = compute_anova(train_df, "Embarked", "Fare")
test_esq_sm = compute_anova(test_df, "Embarked", "Fare")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)


# %% [markdown]
# For the **train set**, the effect of `Embarked` on `Fare` is **medium/high** (0.0793).
#
# For the **test set**, the effect of `Embarked` on `Fare` is **medium/high** (0.1065).
#
# **Conclusion:** the effect of `Embarked` on `Fare` differs by about **2.7%** between the two sets.

# %% [markdown]
# #### Embarked vs Parch
# Let's first write a quick function to plot the proportion of `Embarked` by another discrete variable.

# %%
def plot_embarked_variable(dataset, variable):
    """Plot the proportion of Embarked values within each value of variable.

    :param dataset: pandas DataFrame
    :param variable: discrete variable on the x-axis
    """
    props = pd.crosstab(dataset[variable], dataset["Embarked"], normalize="index").reindex(
        columns=["S", "C", "Q"], fill_value=0.0
    )
    x_pos = list(range(len(props)))
    s_vals = props["S"].to_numpy()
    c_vals = props["C"].to_numpy()
    q_vals = props["Q"].to_numpy()

    _, axs = plt.subplots(1, 1, figsize=(18, 4))
    plt.bar(x_pos, s_vals, color="#08c299")
    plt.bar(x_pos, c_vals, bottom=s_vals, linewidth=0, color="#97de95")
    plt.bar(x_pos, q_vals, bottom=s_vals + c_vals, linewidth=0, color="#fce8aa")
    plt.xticks(x_pos, [str(v) for v in props.index])
    plt.title(f"Proportion of Embarked values by {variable}")
    axs.legend(labels=["S", "C", "Q"])
    axs.yaxis.set_major_formatter(PercentFormatter(xmax=1))


# %% [markdown]
# Train set:

# %%
plot_embarked_variable(train_df, "Parch")
chisq(train_df, "Embarked", "Parch")

# %% [markdown]
# Test set:

# %%
plot_embarked_variable(test_df, "Parch")
chisq(test_df, "Embarked", "Parch")

# %% [markdown]
# **Conclusion:** It is worth noticing that `Embarked` and `Parch` **are not** considered independent on the test set but they **are** on the train set.

# %% [markdown]
# #### Embarked vs SibSp
# Train set:

# %%
plot_embarked_variable(train_df, "SibSp")
chisq(train_df, "Embarked", "SibSp")

# %% [markdown]
# Test set:

# %%
plot_embarked_variable(test_df, "SibSp")
chisq(test_df, "Embarked", "SibSp")

# %% [markdown]
# **Conclusion:** `Embarked` and `SibSp` are not considered independent on the train set but they are on the test set.

# %% [markdown]
# #### Embarked vs Sex
# Train set:

# %%
plot_embarked_variable(train_df, "Sex")
chisq(train_df, "Embarked", "Sex")

# %% [markdown]
# Test set:

# %%
plot_embarked_variable(test_df, "Sex")
chisq(test_df, "Embarked", "Sex")

# %% [markdown]
# It appears that on both sets, the proportion of male is higher from Southampton (S), thus influencing `Survival`.
#
# **Conclusion:** `Embarked` and `Sex` **are not** considered independent both on the train set and test set.

# %% [markdown]
# #### Embarked vs Pclass
# Train set:

# %%
plot_embarked_variable(train_df, "Pclass")
chisq(train_df, "Embarked", "Pclass")

# %% [markdown]
# Test set:

# %%
plot_embarked_variable(test_df, "Pclass")
chisq(test_df, "Embarked", "Pclass")

# %% [markdown]
# It appears that the proportion of wealthy people is higher from Cherbourg (C), thus influencing `Survival`.
#
# **Conclusion:** `Embarked` and `Pclass` are considered **strongly dependent** both on the train set and test set.

# %% [markdown]
# #### Sex vs Age

# %%
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.boxplot(
    y="Age",
    x="Sex",
    hue="Sex",
    legend=False,
    ax=ax1,
    data=train_df,
    linewidth=1,
    saturation=5,
    palette=palette2,
)
ax1.set_title("Train set")
sns.boxplot(
    y="Age",
    x="Sex",
    hue="Sex",
    legend=False,
    ax=ax2,
    data=test_df,
    linewidth=1,
    saturation=5,
    palette=palette2,
)
ax2.set_title("Test set")

# %%
train_esq_sm = compute_anova(train_df, "Sex", "Age")
test_esq_sm = compute_anova(test_df, "Sex", "Age")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)

# %% [markdown]
# For the **train set**, the effect of `Sex` on `Age` is **low** (0.0087).
#
# For the **test set**, the effect of `Sex` on `Age` is **low** (1.6084e-10).
#
# **Conclusion:** the effect of `Sex` on `Age` differs by less than **1%** between the two sets.

# %% [markdown]
# #### Sex vs Fare

# %%
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.boxplot(
    y="Fare",
    x="Sex",
    hue="Sex",
    legend=False,
    ax=ax1,
    data=train_df,
    linewidth=1,
    saturation=5,
    palette=palette2,
)
ax1.set_title("Train set")
sns.boxplot(
    y="Fare",
    x="Sex",
    hue="Sex",
    legend=False,
    ax=ax2,
    data=test_df,
    linewidth=1,
    saturation=5,
    palette=palette2,
)
ax2.set_title("Test set")

# %%
train_esq_sm = compute_anova(train_df, "Sex", "Fare")
test_esq_sm = compute_anova(test_df, "Sex", "Fare")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)


# %% [markdown]
# For the **train set**, the effect of `Sex` on `Fare` is **low/medium** (0.0332).
#
# For the **test set**, the effect of `Sex` on `Fare` is **low/medium** (0.0367).
#
# **Conclusion:** the effect of `Sex` on `Fare` differs for less than **1%** between the two sets.

# %% [markdown]
# #### Sex vs Parch
# Let's first write a quick function to plot the proportion of `Sex` by another discrete variable.

# %%
def plot_sex_variable(dataset, variable):
    """Plot the proportion of Sex values within each value of variable.

    :param dataset: pandas DataFrame
    :param variable: discrete variable on the x-axis
    """
    props = pd.crosstab(dataset[variable], dataset["Sex"], normalize="index").reindex(
        columns=["male", "female"], fill_value=0.0
    )
    x_pos = list(range(len(props)))
    male_vals = props["male"].to_numpy()
    female_vals = props["female"].to_numpy()

    _, axs = plt.subplots(1, 1, figsize=(18, 4))
    plt.bar(x_pos, male_vals, color="#ce2525")
    plt.bar(x_pos, female_vals, bottom=male_vals, linewidth=0, color="#ff6600")
    plt.xticks(x_pos, [str(v) for v in props.index])
    plt.title(f"Proportion of Sex values by {variable}")
    axs.legend(labels=["male", "female"])
    axs.yaxis.set_major_formatter(PercentFormatter(xmax=1))


# %% [markdown]
# Train set:

# %%
plot_sex_variable(train_df, "Parch")
chisq(train_df, "Sex", "Parch")

# %% [markdown]
# Test set:

# %%
plot_sex_variable(test_df, "Parch")
chisq(test_df, "Sex", "Parch")

# %% [markdown]
# **Conclusion:** `Sex` and `Parch` are considered **strongly dependent** both on the train set and test set.

# %% [markdown]
# #### Sex vs SibSp
# Train set:

# %%
plot_sex_variable(train_df, "SibSp")
chisq(train_df, "Sex", "SibSp")

# %% [markdown]
# Test set:

# %%
plot_sex_variable(test_df, "SibSp")
chisq(test_df, "Sex", "SibSp")

# %% [markdown]
# **Conclusion:** `Sex` and `SibSp` are considered **strongly dependent** both on the train set and test set.

# %% [markdown]
# #### Sex vs Pclass
# Train set:

# %%
plot_sex_variable(train_df, "Pclass")
chisq(train_df, "Sex", "Pclass")

# %% [markdown]
# Test set:

# %%
plot_sex_variable(test_df, "Pclass")
chisq(test_df, "Sex", "Pclass")

# %% [markdown]
# **Conclusion:** `Sex` and `Pclass` are considered **strongly dependent** both on the train set and test set.

# %% [markdown]
# #### Pclass vs Age

# %%
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.boxplot(
    y="Age",
    x="Pclass",
    hue="Pclass",
    legend=False,
    ax=ax1,
    data=train_df,
    linewidth=1,
    saturation=5,
    palette=palette3,
)
ax1.set_title("Train set")
sns.boxplot(
    y="Age",
    x="Pclass",
    hue="Pclass",
    legend=False,
    ax=ax2,
    data=test_df,
    linewidth=1,
    saturation=5,
    palette=palette3,
)
ax2.set_title("Test set")

# %%
train_esq_sm = compute_anova(train_df, "Pclass", "Age")
test_esq_sm = compute_anova(test_df, "Pclass", "Age")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)

# %% [markdown]
# For the **train set**, the effect of `Pclass` on `Age` is **high** (0.1391).
#
# For the **test set**, the effect of `Pclass` on `Age` is **high** (0.2553).
#
# **Conclusion:** the effect of `Pclass` on `Age` differs by about **11.6%** between the two sets.

# %% [markdown]
# #### Pclass vs Fare

# %%
_, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))

sns.boxplot(
    y="Fare",
    x="Pclass",
    hue="Pclass",
    legend=False,
    ax=ax1,
    data=train_df,
    linewidth=1,
    saturation=5,
    palette=palette3,
)
ax1.set_title("Train set")
sns.boxplot(
    y="Fare",
    x="Pclass",
    hue="Pclass",
    legend=False,
    ax=ax2,
    data=test_df,
    linewidth=1,
    saturation=5,
    palette=palette3,
)
ax2.set_title("Test set")

# %%
train_esq_sm = compute_anova(train_df, "Pclass", "Fare")
test_esq_sm = compute_anova(test_df, "Pclass", "Fare")

print("ANOVA 1-way for the train set: ", train_esq_sm)
print("ANOVA 1-way for the test set: ", test_esq_sm)


# %% [markdown]
# For the **train set**, the effect of `Pclass` on `Fare` is **high** (0.3531).
#
# For the **test set**, the effect of `Pclass` on `Fare` is **high** (0.3856).
#
# **Conclusion:** the effect of `Pclass` on `Fare` differs by about **3.2%** between the two sets.

# %% [markdown]
# #### Pclass vs Parch
# Let's first write a quick function to plot the proportion of `Pclass` by another discrete variable.

# %%
def plot_pclass_variable(dataset, variable):
    """Plot the proportion of Pclass values within each value of variable.

    :param dataset: pandas DataFrame
    :param variable: discrete variable on the x-axis
    """
    props = pd.crosstab(dataset[variable], dataset["Pclass"], normalize="index").reindex(
        columns=[1, 2, 3], fill_value=0.0
    )
    x_pos = list(range(len(props)))
    first_vals = props[1].to_numpy()
    second_vals = props[2].to_numpy()
    third_vals = props[3].to_numpy()

    _, axs = plt.subplots(1, 1, figsize=(18, 4))
    plt.bar(x_pos, first_vals, color="#264e86")
    plt.bar(x_pos, second_vals, bottom=first_vals, linewidth=0, color="#0074e4")
    plt.bar(x_pos, third_vals, bottom=first_vals + second_vals, linewidth=0, color="#74dbef")
    plt.xticks(x_pos, [str(v) for v in props.index])
    plt.title(f"Proportion of Pclass values by {variable}")
    axs.legend(labels=["1", "2", "3"])
    axs.yaxis.set_major_formatter(PercentFormatter(xmax=1))


# %% [markdown]
# Train set:

# %%
plot_pclass_variable(train_df, "Parch")
chisq(train_df, "Pclass", "Parch")

# %% [markdown]
# Test set:

# %%
plot_pclass_variable(test_df, "Parch")
chisq(test_df, "Pclass", "Parch")

# %% [markdown]
# Even though `Parch == 3` looks noisy across the two splits (only 5 train and 3 test passengers), the overall contingency tables do not reject independence ($p = 0.38$ on train, $p = 0.52$ on test).
#
# **Conclusion:** `Pclass` and `Parch` **are not** statistically dependent at $\alpha = 0.05$ on either set.

# %% [markdown]
# #### Pclass vs SibSp
# Train set:

# %%
plot_pclass_variable(train_df, "SibSp")
chisq(train_df, "Pclass", "SibSp")

# %% [markdown]
# Test set:

# %%
plot_pclass_variable(test_df, "SibSp")
chisq(test_df, "Pclass", "SibSp")

# %% [markdown]
# **Conclusion:** `Pclass` and `SibSp` **are** statistically dependent on both the train set ($p \approx 9.9 \times 10^{-7}$) and the test set ($p \approx 0.031$), largely driven by large families (`SibSp >= 3`) traveling predominantly in 3rd class.

# %% [markdown]
# ## Step 4: Preparing the data for consumption <a id="step4"></a>
# We will proceed with **outliers elimination** and **leakage-free feature engineering** (all imputation statistics, quantile cutoffs, and category vocabularies are fitted strictly on `train_df` and applied to `test_df`).
# ### 4.1 Outliers elimination
# Outliers can hurt model generalization; let's drop a 1% ratio on `train_df` with the **Isolation Forest** algorithm on `Age`, `Fare`, `Parch`, `SibSp`. For details on the algorithm, see the original paper: https://doi.org/10.1109/ICDM.2008.17.

# %%
X_train = train_df[["Age", "Fare", "Parch", "SibSp"]].copy(deep=True).dropna()

std_scaler = StandardScaler()
X_scaled = std_scaler.fit_transform(X_train)

clf = ensemble.IsolationForest(contamination=0.01, random_state=0)
y_pred = clf.fit_predict(X_scaled)

X_train["isOutlier"] = y_pred

outliers_list = X_train.index[X_train["isOutlier"] == -1].tolist()
train_df = train_df.drop(outliers_list)

# %% [markdown]
# #### Deleted outliers (1% ratio)

# %%
X_train[X_train["isOutlier"] == -1]

# %% [markdown]
# ### 4.2. Feature engineering
# Let's now create and transform features using statistics fitted strictly on `train_df` so no test-set information leaks into training.
# ### Sex
# #### Mapping Sex
# Map `Sex` to a binary indicator (`0` = male, `1` = female).

# %%
train_df["Sex"] = train_df["Sex"].map({"male": 0, "female": 1})
test_df["Sex"] = test_df["Sex"].map({"male": 0, "female": 1})

# %% [markdown]
# ### Fare
# #### Imputing Fare
# There is 1 missing `Fare` value in `test_df`; fill missing values using the **training** median.

# %%
fare_median = train_df["Fare"].median()
train_df["Fare"] = train_df["Fare"].fillna(fare_median)
test_df["Fare"] = test_df["Fare"].fillna(fare_median)

# %% [markdown]
# #### Reducing Fare skewness

# %%
# Apply log transform to positive Fare values to reduce right skewness
train_df["Fare"] = train_df["Fare"].map(lambda x: np.log(x) if x > 0 else 0.0)
test_df["Fare"] = test_df["Fare"].map(lambda x: np.log(x) if x > 0 else 0.0)

_, ax = plt.subplots(figsize=(16, 4))
sns.histplot(
    train_df["Fare"],
    ax=ax,
    kde=True,
    stat="density",
    color="#25627D",
    label=f"Train skewness : {train_df['Fare'].skew():.2f}",
)
ax.legend(loc="best")

# %% [markdown]
# #### Making Fare bins
# Fit 6 quantile bin edges on `train_df["Fare"]` and apply the same cutoffs to `test_df`.

# %%
_, fare_bins = pd.qcut(train_df["Fare"], 6, retbins=True)
fare_bins[0] = -np.inf
fare_bins[-1] = np.inf

train_df["FareBin_Code"] = pd.cut(train_df["Fare"], bins=fare_bins, labels=False).astype(int)
test_df["FareBin_Code"] = pd.cut(test_df["Fare"], bins=fare_bins, labels=False).astype(int)

train_df = train_df.drop(columns=["Fare"])
test_df = test_df.drop(columns=["Fare"])

# %% [markdown]
# Let's verify whether log-transforming and quantile-binning `Fare` reduced the train-test divergence.

# %%
logfare_jsd = JSD(
    train_df["FareBin_Code"].to_numpy(),
    test_df["FareBin_Code"].to_numpy(),
    discrete=True,
)
print("Jensen-Shannon divergence of FareBin_Code:", np.mean(logfare_jsd))
print("Standard deviation:", np.std(logfare_jsd))

# %%
_, ax = plt.subplots(figsize=(16, 4))
jsd = pd.DataFrame(np.column_stack([fare_jsd, logfare_jsd]), columns=["Fare", "FareBin_Code"])
sns.boxplot(data=jsd, ax=ax, orient="h", linewidth=1, saturation=5, palette=palette2)
ax.set_title("Jensen-Shannon divergences of raw Fare and binned LogFare")

# %% [markdown]
# Great: binning log-transformed `Fare` **cuts train-test JSD by roughly an order of magnitude** (`~0.033` down to `~0.004` nats), making it a much more consistent feature across splits.

# %% [markdown]
# ### Ticket
# #### Extracting and normalizing the prefix
# Ticket numbers may carry an alphanumeric prefix tied to booking office or class. Strip punctuation (`.` and `/`) and normalize case before one-hot encoding.

# %%
def extract_ticket_prefix(series: pd.Series) -> pd.Series:
    return series.map(
        lambda x: (
            x.replace(".", "").replace("/", "").strip().split()[0].upper()
            if not x.isdigit()
            else "X"
        )
    )


train_df["Ticket"] = extract_ticket_prefix(train_df["Ticket"])
test_df["Ticket"] = extract_ticket_prefix(test_df["Ticket"])

# %% [markdown]
# #### Getting Ticket dummy variables

# %%
train_df = pd.get_dummies(train_df, columns=["Ticket"], drop_first=True)
test_df = pd.get_dummies(test_df, columns=["Ticket"], drop_first=True)

# %% [markdown]
# ### Title
# #### Creating Title
# Extract passenger honorifics from `Name`, normalize French/equivalent forms (`Mlle`, `Ms` -> `Miss`; `Mme` -> `Mrs`), and group titles occurring fewer than 10 times in `train_df` (plus any unseen test titles) into `Rare`.

# %%
def extract_titles(series: pd.Series) -> pd.Series:
    raw = series.map(lambda x: x.split(",")[1].split(".")[0].strip())
    return raw.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})


train_titles = extract_titles(train_df["Name"])
test_titles = extract_titles(test_df["Name"])

frequent_titles = set(train_titles.value_counts()[lambda counts: counts >= 10].index)
title_codes = {"Mr": 0, "Miss": 1, "Mrs": 2, "Master": 3, "Rare": 4}

train_df["Title"] = (
    train_titles.where(train_titles.isin(frequent_titles), "Rare").map(title_codes).astype(int)
)
test_df["Title"] = (
    test_titles.where(test_titles.isin(frequent_titles), "Rare").map(title_codes).astype(int)
)

# %% [markdown]
# #### Getting Title dummy variables
# `Title` is nominal rather than ordinal, so let's create `k - 1` dummy variables out of it.

# %%
train_df = pd.get_dummies(train_df, columns=["Title"], drop_first=True)
test_df = pd.get_dummies(test_df, columns=["Title"], drop_first=True)

# %% [markdown]
# ### Family_Size
# #### Creating Family_Size
# Combine `Parch` and `SibSp` into total aboard family size: `Family_Size = Parch + SibSp + 1`.

# %%
train_df["Family_Size"] = train_df["Parch"] + train_df["SibSp"] + 1
test_df["Family_Size"] = test_df["Parch"] + test_df["SibSp"] + 1

# %%
fs_jsd = JSD(
    train_df["Family_Size"].to_numpy(),
    test_df["Family_Size"].to_numpy(),
    discrete=True,
)
print("Jensen-Shannon divergence of Family_Size:", np.mean(fs_jsd))
print("Standard deviation:", np.std(fs_jsd))

# %%
_, ax = plt.subplots(figsize=(16, 4))
jsd = pd.DataFrame(
    np.column_stack([parch_jsd, sibsp_jsd, fs_jsd]),
    columns=["Parch", "SibSp", "Family_Size"],
)
sns.boxplot(data=jsd, ax=ax, orient="h", linewidth=1, saturation=5, palette=palette3)
ax.set_title("Jensen-Shannon divergences of Parch, SibSp and Family_Size")

# %% [markdown]
# Combining correlated `Parch` and `SibSp` into `Family_Size` preserves their low train-test divergence (`~0.006` nats) while reducing feature dimensionality.

# %% [markdown]
# ### Remaining missing values
# Let's check which columns still contain missing values (`Age`, `Cabin`, and 2 `Embarked` rows in `train_df`):

# %%
print("Train dataset missing columns:")
train_df.loc[:, train_df.isna().any()].isna().sum().to_frame("Missing values").transpose()

# %%
print("Test dataset missing columns:")
test_df.loc[:, test_df.isna().any()].isna().sum().to_frame("Missing values").transpose()

# %% [markdown]
# #### Dropping Name, Parch, SibSp
# Let's drop the raw columns superseded by engineered features:
# * `Name`: used to create `Title`
# * `Parch`: used to create `Family_Size`
# * `SibSp`: used to create `Family_Size`

# %%
train_df = train_df.drop(columns=["Name", "Parch", "SibSp"])
test_df = test_df.drop(columns=["Name", "Parch", "SibSp"])

# %% [markdown]
# ### Embarked
# #### Filling Embarked
# Fill missing `Embarked` values using the training mode (`"S"`).

# %%
embarked_mode = train_df["Embarked"].mode()[0]
train_df["Embarked"] = train_df["Embarked"].fillna(embarked_mode)
test_df["Embarked"] = test_df["Embarked"].fillna(embarked_mode)

# %% [markdown]
# #### Getting Embarked dummy variables

# %%
train_df = pd.get_dummies(train_df, columns=["Embarked"], drop_first=True)
test_df = pd.get_dummies(test_df, columns=["Embarked"], drop_first=True)

# %% [markdown]
# ### Deck
# #### Creating Deck
# Many `Cabin` entries are missing (especially in 3rd class). Fill missing values with `"X"` and extract the leading deck letter, then inspect survival by deck on `train_df`.

# %%
train_df["Cabin"] = train_df["Cabin"].map(lambda x: x[0] if pd.notna(x) else "X")
test_df["Cabin"] = test_df["Cabin"].map(lambda x: x[0] if pd.notna(x) else "X")

# %%
palette9 = [
    "#F8C7AA",
    "#F19B9C",
    "#EA708E",
    "#D54D88",
    "#A73B8F",
    "#7A2995",
    "#5B1F84",
    "#451764",
    "#300F45",
]
cabin_order = ["A", "B", "C", "D", "E", "F", "G", "T", "X"]
g = sns.catplot(
    x="Cabin",
    y="Survived",
    hue="Cabin",
    hue_order=cabin_order,
    legend=False,
    saturation=5,
    aspect=2.5,
    data=train_df,
    kind="bar",
    order=cabin_order,
    palette=palette9,
)

# %% [markdown]
# #### Getting Deck dummy variables

# %%
train_df = pd.get_dummies(train_df, columns=["Cabin"], prefix="Deck", drop_first=True)
test_df = pd.get_dummies(test_df, columns=["Cabin"], prefix="Deck", drop_first=True)

# Align test_df dummy columns to train_df's feature columns (ignoring Survived)
feature_cols_with_age = [c for c in train_df.columns if c != "Survived"]
test_df = test_df.reindex(columns=feature_cols_with_age, fill_value=False)

# %% [markdown]
# ### Age
# #### Imputing Age with MICE (`IterativeImputer`)
# Rather than collapsing ~20% missing `Age` values onto a single median constant, we predict missing ages conditionally from `Pclass`, `Sex`, `FareBin_Code`, `Family_Size`, and the one-hot `Title` indicators using scikit-learn's MICE implementation (`IterativeImputer`, formerly experimental `MICEImputer`), fitted strictly on `train_df`. For example, young boys titled `"Master"` with missing ages are imputed around `0.4-4.7` years rather than `28.0`.

# %%
mice_cols = [
    "Age",
    "Pclass",
    "Sex",
    "FareBin_Code",
    "Family_Size",
    "Title_1",
    "Title_2",
    "Title_3",
    "Title_4",
]
mice_imputer = IterativeImputer(random_state=0, max_iter=20)
train_df["Age"] = np.clip(mice_imputer.fit_transform(train_df[mice_cols])[:, 0], 0.42, 80.0)
test_df["Age"] = np.clip(mice_imputer.transform(test_df[mice_cols])[:, 0], 0.42, 80.0)

# %% [markdown]
# #### Making Age bins
# Fit 5 balanced quintile bin cutoffs (`~[0.42, 19, 26, 30, 40, 80]`) on `train_df["Age"]` and apply them to `test_df`.

# %%
_, age_bins = pd.qcut(train_df["Age"], 5, retbins=True)
age_bins[0] = -np.inf
age_bins[-1] = np.inf

train_df["AgeBin_Code"] = pd.cut(train_df["Age"], bins=age_bins, labels=False).astype(int)
test_df["AgeBin_Code"] = pd.cut(test_df["Age"], bins=age_bins, labels=False).astype(int)

train_df = train_df.drop(columns=["Age"])
test_df = test_df.drop(columns=["Age"])

# %% [markdown]
# Let's compare `Sex`, `Pclass`, and `AgeBin_Code` by `Survived` on `train_df`.

# %%
# Histogram comparison of Sex, Pclass, and AgeBin_Code by Survival
h = sns.FacetGrid(train_df, row="Sex", col="Pclass", hue="Survived")
h.map(plt.hist, "AgeBin_Code", alpha=0.75)
h.add_legend()

# %% [markdown]
# ### A glance at our dataset

# %%
train_df["Survived"] = train_df["Survived"].astype(int)
train_df.sample(5, random_state=0)

# %% [markdown]
# ### 4.3. Data formatting
#
# Separate `X`, `y`, and aligned `X_test`. Feature standardization (`StandardScaler`) is placed inside each scikit-learn `Pipeline` in Step 5 so validation folds never leak mean/variance into training folds.

# %%
X = train_df.drop(columns=["Survived"])
y = train_df["Survived"]
X_test = test_df.reindex(columns=X.columns, fill_value=False)

# %% [markdown]
# ## Step 5: Modeling the data <a id="step5"></a>
# ### 5.1. Model performance with Stratified Cross-Validation (CV)
# Compare baseline classification pipelines (`StandardScaler` + classifier) from `scikit-learn`, `xgboost`, `lightgbm`, and `catboost` across 10 stratified 70/30 splits (`StratifiedShuffleSplit`).

# %%
def make_scaled_pipeline(estimator):
    return Pipeline([("scaler", StandardScaler()), ("clf", estimator)])


MLA = [
    ensemble.RandomForestClassifier(random_state=0),
    neighbors.KNeighborsClassifier(),
    XGBClassifier(random_state=0, eval_metric="logloss"),
    lgb.LGBMClassifier(verbosity=-1, random_state=0),
    CatBoostClassifier(
        iterations=100, logging_level="Silent", random_seed=0, allow_writing_files=False
    ),
]

cv_split = model_selection.StratifiedShuffleSplit(
    n_splits=10, test_size=0.3, train_size=0.7, random_state=0
)

mla_rows = []
for alg in MLA:
    mla_name = alg.__class__.__name__
    pipe = make_scaled_pipeline(alg)
    cv_results = model_selection.cross_validate(pipe, X, y, cv=cv_split, return_train_score=True)

    mla_rows.append(
        {
            "MLA Name": mla_name,
            "MLA Parameters": str(alg.get_params()),
            "MLA Train Accuracy Mean": cv_results["train_score"].mean(),
            "MLA Test Accuracy Mean": cv_results["test_score"].mean(),
            "MLA Test Accuracy 3*STD": cv_results["test_score"].std() * 3,
            "MLA Time": cv_results["fit_time"].mean(),
        }
    )

MLA_compare = pd.DataFrame(mla_rows).sort_values(by=["MLA Test Accuracy Mean"], ascending=False)
MLA_compare

# %%
_, ax = plt.subplots(figsize=(16, 6))

sns.barplot(
    x="MLA Test Accuracy Mean",
    y="MLA Name",
    hue="MLA Name",
    legend=False,
    ax=ax,
    data=MLA_compare,
    palette=sns.color_palette("coolwarm_r", len(MLA_compare)),
)

plt.title("Machine Learning Algorithm Cross-Validation Accuracy")
plt.xlabel("Mean CV Test Accuracy (proportion)")
plt.ylabel("Algorithm")

# %% [markdown]
# So as we can see, the top tree-based models achieve closely grouped cross-validation accuracy around **81-83%**.

# %% [markdown]
# ### 5.2. Tune the model with ensemble methods
#
# Let's leverage ensemble voting across our 5 pipelines:
# * **hard voting**: predicted class is the majority vote across estimators
# * **soft voting**: predicted class is the argmax of the average predicted class probabilities

# %%
def build_voting_estimators():
    return [
        ("rfc", make_scaled_pipeline(ensemble.RandomForestClassifier(random_state=0))),
        ("knn", make_scaled_pipeline(neighbors.KNeighborsClassifier())),
        ("xgb", make_scaled_pipeline(XGBClassifier(random_state=0, eval_metric="logloss"))),
        ("lgb", make_scaled_pipeline(lgb.LGBMClassifier(verbosity=-1, random_state=0))),
        (
            "cat",
            make_scaled_pipeline(
                CatBoostClassifier(
                    iterations=100,
                    logging_level="Silent",
                    random_seed=0,
                    allow_writing_files=False,
                )
            ),
        ),
    ]


vote_est = build_voting_estimators()

# Hard vote or majority rules
vote_hard = ensemble.VotingClassifier(estimators=vote_est, voting="hard")
vote_hard_cv = model_selection.cross_validate(vote_hard, X, y, cv=cv_split, return_train_score=True)
vote_hard.fit(X, y)

print(f"Hard Voting Training score mean: {vote_hard_cv['train_score'].mean() * 100:.2f}%")
print(f"Hard Voting Test score mean: {vote_hard_cv['test_score'].mean() * 100:.2f}%")
print(f"Hard Voting Test score 3*std: +/- {vote_hard_cv['test_score'].std() * 100 * 3:.2f}%")
print("-" * 15)

# Soft vote or average probabilities
vote_soft = ensemble.VotingClassifier(estimators=vote_est, voting="soft")
vote_soft_cv = model_selection.cross_validate(vote_soft, X, y, cv=cv_split, return_train_score=True)
vote_soft.fit(X, y)

print(f"Soft Voting Training score mean: {vote_soft_cv['train_score'].mean() * 100:.2f}%")
print(f"Soft Voting Test score mean: {vote_soft_cv['test_score'].mean() * 100:.2f}%")
print(f"Soft Voting Test score 3*std: +/- {vote_soft_cv['test_score'].std() * 100 * 3:.2f}%")
print("-" * 15)

# %% [markdown]
# Now let's run `GridSearchCV` (optimizing `roc_auc` across stratified CV splits) over multi-value hyperparameter grids for each pipeline before combining them.

# %%
grid_param = [
    [
        {
            # RandomForestClassifier
            "clf__criterion": ["gini", "entropy"],
            "clf__max_depth": [6, 8],
            "clf__n_estimators": [100, 200],
        }
    ],
    [
        {
            # KNeighborsClassifier
            "clf__n_neighbors": [5, 7, 9],
            "clf__weights": ["uniform", "distance"],
        }
    ],
    [
        {
            # XGBClassifier
            "clf__learning_rate": [0.03, 0.05],
            "clf__max_depth": [4, 6],
            "clf__min_child_weight": [3, 6],
            "clf__n_estimators": [150],
        }
    ],
    [
        {
            # LightGBMClassifier
            "clf__learning_rate": [0.03, 0.05],
            "clf__n_estimators": [150],
            "clf__num_leaves": [15, 31],
            "clf__max_depth": [6, -1],
        }
    ],
    [
        {
            # CatBoostClassifier
            "clf__depth": [4, 6],
            "clf__learning_rate": [0.03, 0.05],
            "clf__l2_leaf_reg": [3],
            "clf__iterations": [200],
            "clf__thread_count": [4],
        }
    ],
]

start_total = time.perf_counter()
for (_, pipe), param in zip(vote_est, grid_param, strict=True):
    start = time.perf_counter()
    best_search = model_selection.GridSearchCV(
        estimator=pipe, param_grid=param, cv=cv_split, scoring="roc_auc"
    )
    best_search.fit(X, y)
    run = time.perf_counter() - start

    best_param = best_search.best_params_
    clf_name = pipe.named_steps["clf"].__class__.__name__
    print(
        f"Best parameters for {clf_name}: {best_param} "
        f"(ROC-AUC={best_search.best_score_:.4f}, {run:.2f}s)"
    )
    pipe.set_params(**best_param)

run_total = time.perf_counter() - start_total
print(f"Total optimization time was {run_total / 60:.2f} minutes.")
print("-" * 15)

# %%
# Hard vote w/Tuned Hyperparameters
grid_hard = ensemble.VotingClassifier(estimators=vote_est, voting="hard")
grid_hard_cv = model_selection.cross_validate(grid_hard, X, y, cv=cv_split, return_train_score=True)
grid_hard.fit(X, y)

print(
    "Hard Voting w/Tuned Hyperparameters Training score mean: "
    f"{grid_hard_cv['train_score'].mean() * 100:.2f}%"
)
print(
    "Hard Voting w/Tuned Hyperparameters Test score mean: "
    f"{grid_hard_cv['test_score'].mean() * 100:.2f}%"
)
print(
    "Hard Voting w/Tuned Hyperparameters Test score 3*std: +/- "
    f"{grid_hard_cv['test_score'].std() * 100 * 3:.2f}%"
)
print("-" * 15)

# Soft vote w/Tuned Hyperparameters
grid_soft = ensemble.VotingClassifier(estimators=vote_est, voting="soft")
grid_soft_cv = model_selection.cross_validate(grid_soft, X, y, cv=cv_split, return_train_score=True)
grid_soft.fit(X, y)

print(
    "Soft Voting w/Tuned Hyperparameters Training score mean: "
    f"{grid_soft_cv['train_score'].mean() * 100:.2f}%"
)
print(
    "Soft Voting w/Tuned Hyperparameters Test score mean: "
    f"{grid_soft_cv['test_score'].mean() * 100:.2f}%"
)
print(
    "Soft Voting w/Tuned Hyperparameters Test score 3*std: +/- "
    f"{grid_soft_cv['test_score'].std() * 100 * 3:.2f}%"
)
print("-" * 15)

# %% [markdown]
# ### 5.3. Submission
# Let's inspect the predicted survival distribution on the unlabeled test set.

# %%
test_predictions = pd.Series(
    grid_soft.predict(X_test).astype(int), index=X_test.index, name="Survived"
)
print("Predicted Test Survival Distribution:\n", test_predictions.value_counts(normalize=True))
submit = test_predictions.to_frame()
# submit.to_csv("../output/submission.csv", index=True)

# %% [markdown]
# In practice on the Kaggle public leaderboard, high-dimensional one-hot representations (`Ticket_*`, `Deck_*`, `Embarked_*`) can score slightly below cross-validation (~0.799 historically) when rare categories shift between splits.

# %% [markdown]
# ## Step 6: Drawing conclusions <a id="step6"></a>
# High-cardinality indicator columns (`Ticket_*`, `Deck_*`) allow tree ensembles to memorize small training subgroups whose distributions differ slightly in the test set — a classic sign of **overfitting**.
#
# Generally, on small tabular datasets ($N < 1{,}000$), **simpler, lower-variance representations generalize better**. Remember the mapping of $X$ to $\widetilde{X}$? Let's build a compact feature representation retaining only the most stable, high-signal predictors.
#
# ### 6.1. Simplifying our datasets
#
# #### Dropping Deck, Embarked and Ticket
# Drop the high-variance / redundant dummy groups (`Deck_*`, `Embarked_*`, `Ticket_*`).

# %%
ambiguous_cols = [c for c in X.columns if c.startswith(("Deck_", "Embarked_", "Ticket_"))]
simple_train_df = train_df.drop(columns=ambiguous_cols).copy()
simple_test_df = X_test.drop(columns=ambiguous_cols).copy()

# %% [markdown]
# #### Simplifying Age
# Create the `Young` boolean feature indicating whether the passenger falls in the youngest two MICE age quintiles (`AgeBin_Code < 2`, roughly $\le 26$ years old, ~41% of passengers).

# %%
simple_train_df["Young"] = (simple_train_df["AgeBin_Code"] < 2).astype(int)
simple_test_df["Young"] = (simple_test_df["AgeBin_Code"] < 2).astype(int)

simple_train_df = simple_train_df.drop(columns=["AgeBin_Code"])
simple_test_df = simple_test_df.drop(columns=["AgeBin_Code"])

# %% [markdown]
# #### Merging Pclass and Sex
# Combine `Pclass` and `Sex` into a 6-level interaction feature and create `k - 1 = 5` non-collinear dummy indicators (`drop_first=True`).

# %%
for df in (simple_train_df, simple_test_df):
    df["Pclass_Sex"] = (
        "P" + df["Pclass"].astype(str) + "_" + df["Sex"].map({0: "Male", 1: "Female"})
    )

simple_train_df = pd.get_dummies(
    simple_train_df.drop(columns=["Pclass", "Sex"]), columns=["Pclass_Sex"], drop_first=True
)
simple_test_df = pd.get_dummies(
    simple_test_df.drop(columns=["Pclass", "Sex"]), columns=["Pclass_Sex"], drop_first=True
)

# %%
simple_train_df.sample(5, random_state=0)

# %% [markdown]
# ### 6.2. Data formatting
# Separate our compact `X_simple`, `y_simple`, and aligned `X_test_simple` (scaling remains encapsulated inside each `Pipeline`).

# %%
X_simple = simple_train_df.drop(columns=["Survived"])
y_simple = simple_train_df["Survived"]
X_test_simple = simple_test_df.reindex(columns=X_simple.columns, fill_value=False)

# %% [markdown]
# ### 6.3. Hyper-parameter tuning and ensemble methods
# Tune a fresh set of pipelines tailored to the compact feature space and evaluate hard and soft voting.

# %%
simple_vote_est = build_voting_estimators()

start_total = time.perf_counter()
for (_, pipe), param in zip(simple_vote_est, grid_param, strict=True):
    start = time.perf_counter()
    best_search = model_selection.GridSearchCV(
        estimator=pipe, param_grid=param, cv=cv_split, scoring="roc_auc"
    )
    best_search.fit(X_simple, y_simple)
    run = time.perf_counter() - start

    best_param = best_search.best_params_
    clf_name = pipe.named_steps["clf"].__class__.__name__
    print(
        f"Best parameters for {clf_name}: {best_param} "
        f"(ROC-AUC={best_search.best_score_:.4f}, {run:.2f}s)"
    )
    pipe.set_params(**best_param)

run_total = time.perf_counter() - start_total
print(f"Total optimization time was {run_total / 60:.2f} minutes.")
print("-" * 15)

# %%
# Hard vote w/Tuned Hyperparameters (simplified feature set)
simple_grid_hard = ensemble.VotingClassifier(estimators=simple_vote_est, voting="hard")
simple_hard_cv = model_selection.cross_validate(
    simple_grid_hard, X_simple, y_simple, cv=cv_split, return_train_score=True
)
simple_grid_hard.fit(X_simple, y_simple)

print(
    "Hard Voting (Simplified) Training score mean: "
    f"{simple_hard_cv['train_score'].mean() * 100:.2f}%"
)
print(f"Hard Voting (Simplified) Test score mean: {simple_hard_cv['test_score'].mean() * 100:.2f}%")
print(
    "Hard Voting (Simplified) Test score 3*std: +/- "
    f"{simple_hard_cv['test_score'].std() * 100 * 3:.2f}%"
)
print("-" * 15)

# Soft vote w/Tuned Hyperparameters (simplified feature set)
simple_grid_soft = ensemble.VotingClassifier(estimators=simple_vote_est, voting="soft")
simple_soft_cv = model_selection.cross_validate(
    simple_grid_soft, X_simple, y_simple, cv=cv_split, return_train_score=True
)
simple_grid_soft.fit(X_simple, y_simple)

print(
    "Soft Voting (Simplified) Training score mean: "
    f"{simple_soft_cv['train_score'].mean() * 100:.2f}%"
)
print(f"Soft Voting (Simplified) Test score mean: {simple_soft_cv['test_score'].mean() * 100:.2f}%")
print(
    "Soft Voting (Simplified) Test score 3*std: +/- "
    f"{simple_soft_cv['test_score'].std() * 100 * 3:.2f}%"
)
print("-" * 15)

# %% [markdown]
# Notice how the simplified representation shrinks the train-test generalization gap substantially while maintaining strong cross-validation accuracy.

# %% [markdown]
# ### 6.4. Submission
# Prepare the final test-set predictions from the simplified ensemble.

# %%
simple_predictions = pd.Series(
    simple_grid_soft.predict(X_test_simple).astype(int), index=X_test_simple.index, name="Survived"
)
print("Predicted Test Survival Distribution:\n", simple_predictions.value_counts(normalize=True))
submit = simple_predictions.to_frame()
# submit.to_csv("../output/submission.csv", index=True)

# %% [markdown]
# ## Changelog
# * **v2:** Modernized for Python 3.14; replaced sample-vector JSD with bootstrap histogram/PMF JSD; fixed 1-way ANOVA (`Continuous ~ C(Group)`) and $\chi^2$ categorical analysis; eliminated train-test and pre-CV scaling leakage via `IterativeImputer` (MICE), `Pipeline(StandardScaler(), ...)`, and `StratifiedShuffleSplit`; updated external references.
# * **v1:** Initial submission.

# %% [markdown]
# *Comments and critical feedback are always welcome.*
#
