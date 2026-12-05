"""Reusable plotting functions. Every function RETURNS a matplotlib Figure
(use st.pyplot(fig) in Streamlit, or fig.savefig(...) in scripts)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from app import analysis as an

sns.set_theme(style='whitegrid')


def plot_time_series(df, resample='D'):
    """Consumption over time, resampled (D = daily mean, H = hourly mean)."""
    series = df.set_index('date')[an.TARGET].resample(resample).mean()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(series.index, series.values, linewidth=1)
    ax.set(title=f'Appliance energy over time (mean per {resample})', xlabel='Date', ylabel='Wh')
    fig.tight_layout()
    return fig


def plot_distribution(df):
    """Histogram + boxplot showing the right-skewed consumption distribution."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df[an.TARGET], bins=60, ax=a1)
    a1.set(title='Distribution of consumption', xlabel='Wh')
    sns.boxplot(x=df[an.TARGET], ax=a2)
    a2.set(title='Boxplot (outliers = candidate anomalies)', xlabel='Wh')
    fig.tight_layout()
    return fig


def plot_hourly(df):
    prof = an.hourly_profile(df)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(prof.index, prof['mean'], marker='o', label='Mean')
    ax.plot(prof.index, prof['median'], marker='s', label='Median')
    ax.set(title='Average consumption by hour of day', xlabel='Hour', ylabel='Wh', xticks=range(0, 24, 2))
    ax.legend()
    fig.tight_layout()
    return fig


def plot_daily(df):
    prof = an.daily_profile(df)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=prof.index, y=prof.values, ax=ax, color='steelblue')
    ax.set(title='Average consumption by day of week', xlabel='', ylabel='Wh')
    fig.tight_layout()
    return fig


def plot_monthly(df):
    prof = an.monthly_profile(df)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=prof.index, y=prof['mean'], ax=ax, color='seagreen')
    ax.set(title='Average consumption by month', xlabel='Month', ylabel='Wh')
    fig.tight_layout()
    return fig


def plot_weekday_weekend(df):
    table = an.weekday_weekend(df)
    fig, ax = plt.subplots(figsize=(9, 4))
    for col in table.columns:
        ax.plot(table.index, table[col], marker='o', label=col)
    ax.set(title='Weekday vs weekend hourly pattern', xlabel='Hour', ylabel='Wh', xticks=range(0, 24, 2))
    ax.legend()
    fig.tight_layout()
    return fig


def plot_heatmap(df):
    fig, ax = plt.subplots(figsize=(11, 4))
    sns.heatmap(an.heatmap_table(df), cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Wh'})
    ax.set(title='Mean consumption: day of week x hour', xlabel='Hour', ylabel='')
    fig.tight_layout()
    return fig


def plot_peaks(df, quantile=0.95):
    info = an.peak_periods(df, quantile)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(info['peak_hours'].index, info['peak_hours'].values, color='firebrick')
    ax.set(title=f'Peak readings (top {round((1-quantile)*100)}%, >= {info["threshold"]:.0f} Wh) by hour',
           xlabel='Hour', ylabel='Number of peak readings', xticks=range(0, 24, 2))
    fig.tight_layout()
    return fig


def plot_correlations(df, top=10):
    corr = an.correlations(df, top)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=corr.values, y=corr.index, ax=ax, color='slategray')
    ax.set(title=f'Top {top} correlations with {an.TARGET}', xlabel='Pearson r')
    fig.tight_layout()
    return fig
